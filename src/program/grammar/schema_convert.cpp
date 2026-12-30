// src/program/grammar/schema_convert.cpp - SchemaNode tree -> GBNF. See schema_internal.hpp.
#include <algorithm>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "schema_internal.hpp"

namespace granite::program::grammar {

namespace {

std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) o += sep;
        o += v[i];
    }
    return o;
}

std::string repeat(const std::string& s, size_t n) {
    std::string r;
    for (size_t i = 0; i < n; ++i) r += s;
    return r;
}

std::vector<std::string> split(const std::string& str, const std::string& delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);
    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }
    parts.push_back(str.substr(start));
    return parts;
}

// Every run of characters that cannot be in a rule name becomes one '-'.
std::string sanitize(const std::string& in) {
    std::string o;
    bool gap = false;
    for (char c : in) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
        if (ok) {
            if (gap) o += '-';
            gap = false;
            o += c;
        } else {
            gap = true;
        }
    }
    if (gap) o += '-';
    return o;
}

std::string build_repetition(const std::string& item_rule, int min_items, int max_items,
                             const std::string& separator_rule = "") {
    auto has_max = max_items != (std::numeric_limits<int>::max)();

    if (max_items == 0) return "";
    if (min_items == 0 && max_items == 1) return item_rule + "?";

    if (separator_rule.empty()) {
        if (min_items == 1 && !has_max) return item_rule + "+";
        if (min_items == 0 && !has_max) return item_rule + "*";
        return item_rule + "{" + std::to_string(min_items) + "," + (has_max ? std::to_string(max_items) : "") + "}";
    }

    auto result = item_rule + " " +
                  build_repetition("(" + separator_rule + " " + item_rule + ")", min_items == 0 ? 0 : min_items - 1,
                                   has_max ? max_items - 1 : max_items);
    if (min_items == 0) result = "(" + result + ")?";
    return result;
}

std::string digits_of(WideInt v) {   // of 0 or more
    std::string s;
    do s.insert(s.begin(), (char) ('0' + (int) (v % 10)));
    while ((v /= 10) > 0);
    return s;
}

void build_min_max_int(std::optional<WideInt> min_bound, std::optional<WideInt> max_bound, std::stringstream& out,
                       int decimals_left = 16, bool top_level = true) {
    const bool has_min = min_bound.has_value(), has_max = max_bound.has_value();
    WideInt min_value = min_bound.value_or(0), max_value = max_bound.value_or(0);

    auto digit_range = [&](char from, char to) {
        out << "[";
        if (from == to) {
            out << from;
        } else {
            out << from << "-" << to;
        }
        out << "]";
    };
    auto more_digits = [&](int min_digits, int max_digits) {
        max_digits = (std::max)(max_digits, min_digits);   // a bound longer than the digits left still takes its own
        out << "[0-9]";
        if (min_digits == max_digits && min_digits == 1) return;
        out << "{";
        out << min_digits;
        if (max_digits != min_digits) {
            out << ",";
            if (max_digits != (std::numeric_limits<int>::max)()) out << max_digits;
        }
        out << "}";
    };
    std::function<void(const std::string_view&, const std::string_view&)> uniform_range =
        [&](const std::string_view& from, const std::string_view& to) {
            size_t i = 0;
            while (i < from.length() && i < to.length() && from[i] == to[i]) i++;
            if (i > 0) out << "\"" << from.substr(0, i) << "\"";
            if (i < from.length() && i < to.length()) {
                if (i > 0) out << " ";
                auto sub_len = from.length() - i - 1;
                if (sub_len > 0) {
                    auto from_sub = from.substr(i + 1);
                    auto to_sub = to.substr(i + 1);
                    auto sub_zeros = repeat("0", sub_len);
                    auto sub_nines = repeat("9", sub_len);

                    auto to_reached = false;
                    out << "(";
                    if (from_sub == sub_zeros) {
                        digit_range(from[i], (char) (to[i] - 1));
                        out << " ";
                        more_digits((int) sub_len, (int) sub_len);
                    } else {
                        out << "[" << from[i] << "] ";
                        out << "(";
                        uniform_range(from_sub, sub_nines);
                        out << ")";
                        if (from[i] < to[i] - 1) {
                            out << " | ";
                            if (to_sub == sub_nines) {
                                digit_range((char) (from[i] + 1), to[i]);
                                to_reached = true;
                            } else {
                                digit_range((char) (from[i] + 1), (char) (to[i] - 1));
                            }
                            out << " ";
                            more_digits((int) sub_len, (int) sub_len);
                        }
                    }
                    if (!to_reached) {
                        out << " | ";
                        digit_range(to[i], to[i]);
                        out << " ";
                        uniform_range(sub_zeros, to_sub);
                    }
                    out << ")";
                } else {
                    out << "[" << from[i] << "-" << to[i] << "]";
                }
            }
        };

    if (has_min && has_max) {
        if (min_value < 0 && max_value < 0) {
            out << "\"-\" (";
            build_min_max_int(-max_value, -min_value, out, decimals_left, /* top_level= */ true);
            out << ")";
            return;
        }

        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(0, -min_value, out, decimals_left, /* top_level= */ true);
            out << ") | ";
            min_value = 0;
        }

        auto min_s = digits_of(min_value);
        auto max_s = digits_of(max_value);
        auto min_digits = min_s.length();
        auto max_digits = max_s.length();

        for (auto digits = min_digits; digits < max_digits; digits++) {
            uniform_range(min_s, repeat("9", digits));
            min_s = "1" + repeat("0", digits);
            out << " | ";
        }
        uniform_range(min_s, max_s);
        return;
    }

    auto less_decimals = (std::max)(decimals_left - 1, 1);

    // the digits of a number at or above `low`, itself digits: `low` keeps its zeros, so that a number that starts with
    // the same digits is as long.  `first`: these are the number's first digits, which are no zero
    std::function<void(std::string_view, int, bool)> at_least = [&](std::string_view low, int left, bool first) {
        const int len = (int) low.length(), rest = (std::max)(left - 1, 1);
        if (low.find_first_not_of('0') == std::string_view::npos) {
            more_digits(len, left);
            return;
        }
        const char c = low[0], start = first ? '1' : '0';
        if (c > start) {
            digit_range(start, (char) (c - 1));
            out << " ";
            more_digits(len, rest);
            out << " | ";
        }
        if (len == 1) {
            digit_range(c, '9');
            out << " ";
            more_digits(0, rest);
            return;
        }
        digit_range(c, c);
        out << " (";
        at_least(low.substr(1), rest, false);
        out << ")";
        if (c < '9') {
            out << " | ";
            digit_range((char) (c + 1), '9');
            out << " ";
            more_digits(len - 1, rest);
        }
    };

    if (has_min) {
        if (min_value < 0) {
            out << "\"-\" (";
            build_min_max_int(std::nullopt, -min_value, out, decimals_left, /* top_level= */ false);
            out << ") | [0] | [1-9] ";
            more_digits(0, decimals_left - 1);
        } else if (min_value == 0) {
            out << "[0] | [1-9] ";
            more_digits(0, less_decimals);
        } else {
            at_least(digits_of(min_value), decimals_left, top_level);
        }
        return;
    }

    if (has_max) {
        if (max_value >= 0) {
            if (top_level) {
                out << "\"-\" [1-9] ";
                more_digits(0, less_decimals);
                out << " | ";
            }
            build_min_max_int(0, max_value, out, decimals_left, /* top_level= */ true);
        } else {
            out << "\"-\" (";
            build_min_max_int(-max_value, std::nullopt, out, decimals_left, /* top_level= */ true);
            out << ")";
        }
        return;
    }

    throw std::runtime_error("At least one of min_value or max_value must be set");
}

const char* const kSpaceRule = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
    std::string content;
    std::vector<std::string> deps;
};

const std::unordered_map<std::string, BuiltinRule>& primitive_rules() {
    static const std::unordered_map<std::string, BuiltinRule> t = {
        {"boolean", {"(\"true\" | \"false\")", {}}},
        {"decimal-part", {"[0-9]{1,16}", {}}},
        {"integral-part", {"[0] | [1-9] [0-9]{0,15}", {}}},
        {"number", {"(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", {"integral-part", "decimal-part"}}},
        {"integer", {"(\"-\"? integral-part)", {"integral-part"}}},
        {"value", {"object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null"}}},
        {"object", {"\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", {"string", "value"}}},
        {"array", {"\"[\" space ( value (\",\" space value)* )? space \"]\"", {"value"}}},
        {"uuid", {"\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", {}}},
        {"char", {"[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {}}},
        {"string", {"\"\\\"\" char* \"\\\"\"", {"char"}}},
        {"null", {"\"null\"", {}}},
    };
    return t;
}

const std::unordered_map<std::string, BuiltinRule>& string_format_rules() {
    static const std::unordered_map<std::string, BuiltinRule> t = {
        {"date", {"[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {}}},
        {"time", {"([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {}}},
        {"date-time", {"date \"T\" time", {"date", "time"}}},
        {"date-string", {"\"\\\"\" date \"\\\"\"", {"date"}}},
        {"time-string", {"\"\\\"\" time \"\\\"\"", {"time"}}},
        {"date-time-string", {"\"\\\"\" date-time \"\\\"\"", {"date-time"}}},
    };
    return t;
}

bool is_reserved_name(const std::string& name) {
    static const std::unordered_set<std::string> reserved = [] {
        std::unordered_set<std::string> s;
        s.insert("root");
        for (const auto& p : primitive_rules()) s.insert(p.first);
        for (const auto& p : string_format_rules()) s.insert(p.first);
        return s;
    }();
    return reserved.find(name) != reserved.end();
}

const int kMaxPatternDepth = 100;
const size_t kMaxKeyLength = 400;   // the groups in groups of not_strings that a grammar may have

bool non_literal(char c) {
    switch (c) {
        case '|': case '.': case '(': case ')': case '[': case ']': case '{': case '}': case '*': case '+': case '?':
        case '^': case '$':
            return true;
        default:
            return false;
    }
}

bool escaped_in_regexps_but_not_in_literals(char c) {
    switch (c) {
        case '^': case '$': case '.': case '[': case ']': case '(': case ')': case '|': case '{': case '}': case '*':
        case '+': case '?':
            return true;
        default:
            return false;
    }
}

// The length of a backslash escape the GBNF parser understands at `pos`, 0 if it is not one.
size_t gbnf_escape_length(const std::string& pattern, size_t pos) {
    if (pos + 1 >= pattern.length() || pattern[pos] != '\\') return 0;
    size_t n_hex = 0;
    switch (pattern[pos + 1]) {
        case 'x': n_hex = 2; break;
        case 'u': n_hex = 4; break;
        case 'U': n_hex = 8; break;
        case 't': case 'r': case 'n': case '\\': case '"': case '[': case ']': case '-':
            return 2;
        default:
            return 0;
    }
    if (pos + 2 + n_hex > pattern.length()) return 0;
    for (size_t i = pos + 2; i < pos + 2 + n_hex; i++) {
        char h = pattern[i];
        if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return 0;
    }
    return 2 + n_hex;
}

// Bytes below 0x20 and 0x7F as GBNF \xNN escapes; every other byte passes through untouched. A JSON schema can
// carry a raw control byte (a decoded \u0000 escape in a pattern or an enum string), and the grammar parser reads its
// text as a C string: a raw NUL would end the text mid-rule ("unexpected end of input"). The escape names the
// same code point and keeps the grammar text free of control bytes.
std::string gbnf_escape_ctl(const std::string& s) {
    static const char* hexd = "0123456789abcdef";
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        unsigned char v = (unsigned char) c;
        if (v < 0x20 || v == 0x7F) {
            out += "\\x";
            out += hexd[v >> 4];
            out += hexd[v & 0xF];
        } else {
            out += c;
        }
    }
    return out;
}

// The characters of `s` as members of a GBNF class.
std::string gbnf_escape_class(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\' || c == '[' || c == ']' || c == '-') out += '\\';
        if (c == '^') out += "\\x5E";
        else out += gbnf_escape_ctl(std::string(1, c));
    }
    return out;
}

// UTF-8 code points of `s`; a malformed byte ends the walk.
std::vector<uint32_t> utf8_points(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0 || i + (size_t) len > s.size()) break;
        uint32_t v = len == 1 ? c : c & (0xFFu >> (len + 1));
        bool ok = true;
        for (int k = 1; k < len; ++k) {
            unsigned char d = (unsigned char) s[i + (size_t) k];
            if ((d & 0xC0) != 0x80) { ok = false; break; }
            v = (v << 6) | (d & 0x3F);
        }
        if (!ok) break;
        out.push_back(v);
        i += (size_t) len;
    }
    return out;
}

std::string cpt_to_utf8(uint32_t c) {
    std::string o;
    if (c < 0x80) {
        o += (char) c;
    } else if (c < 0x800) {
        o += (char) (0xC0 | (c >> 6));
        o += (char) (0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        o += (char) (0xE0 | (c >> 12));
        o += (char) (0x80 | ((c >> 6) & 0x3F));
        o += (char) (0x80 | (c & 0x3F));
    } else {
        o += (char) (0xF0 | (c >> 18));
        o += (char) (0x80 | ((c >> 12) & 0x3F));
        o += (char) (0x80 | ((c >> 6) & 0x3F));
        o += (char) (0x80 | (c & 0x3F));
    }
    return o;
}

// One character of a regular expression, the GBNF text for it and its length in the expression.
struct PatternChar {
    uint32_t point;
    std::string text;
    size_t length;
};

// Whether a JSON string holds `c` only as an escape.
bool json_escapes(uint32_t c) { return c < 0x20 || c == '"' || c == '\\'; }

// The characters `ranges` holds, or all others when `negated`.
struct CharClass {
    bool negated = false;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;

    bool has(uint32_t c) const {
        return negated != std::any_of(ranges.begin(), ranges.end(), [&](const auto& r) { return r.first <= c && c <= r.second; });
    }
    bool escaped() const {   // whether JSON escapes one of them
        for (uint32_t c = 0; c <= '\\'; ++c)
            if (json_escapes(c) && has(c)) return true;
        return false;
    }
};

// One character of an escaped() class inside a JSON string, as itself or as its escape. `body`: the class in GBNF,
// without brackets and `^`.
std::string json_char_class(const CharClass& chars, const std::string& body) {
    std::string letters, codes;
    for (const auto& [c, letter] : {std::pair{'"', '"'}, {'\\', '\\'}, {'\b', 'b'}, {'\f', 'f'}, {'\n', 'n'}, {'\r', 'r'}, {'\t', 't'}})
        if (chars.has((uint32_t) c)) letters += letter;
    for (const uint32_t row : {0u, 1u, 2u, 5u}) {   // \u00XX: the first digit, and which second ones
        std::string digits;
        for (uint32_t low = 0; low < 16; ++low)
            if (json_escapes(row * 16 + low) && chars.has(row * 16 + low)) digits += std::string(1, "0123456789abcdef"[low]) + (low > 9 ? std::string(1, "ABCDEF"[low - 10]) : "");
        if (!digits.empty()) codes += (codes.empty() ? "\"" : " | \"") + std::to_string(row) + "\" [" + digits + "]";
    }
    std::string raw = chars.negated ? "^\"\\\\\\x00-\\x1F" + body : "";
    if (!chars.negated) {
        for (const auto& [low, high] : chars.ranges)
            for (const auto& [first, last] : {std::pair{0x20u, 0x21u}, {0x23u, 0x5Bu}, {0x5Du, 0x10FFFFu}}) {
                const uint32_t from = std::max(low, first), to = std::min(high, last);
                if (from <= to) raw += gbnf_escape_class(cpt_to_utf8(from)) + (from < to ? "-" + gbnf_escape_class(cpt_to_utf8(to)) : "");
            }
    }
    return (raw.empty() ? "" : "[" + raw + "] | ") + "[\\\\] (" + (letters.empty() ? "" : "[" + gbnf_escape_class(letters) + "] | ") + "\"u00\" (" + codes + "))";
}

// A trie over the code points of a set of strings.
struct Trie {
    struct Node {
        std::map<uint32_t, size_t> children;
        int32_t pattern = -1;
    };
    std::vector<Node> nodes;
    int32_t n_patterns = 0;

    explicit Trie(const std::vector<std::string>& words) {
        nodes.emplace_back();
        for (const auto& w : words) {
            size_t cur = 0;
            for (uint32_t ch : utf8_points(w)) {
                auto it = nodes[cur].children.find(ch);
                if (it == nodes[cur].children.end()) {
                    nodes.emplace_back();
                    size_t child = nodes.size() - 1;
                    nodes[cur].children[ch] = child;
                    cur = child;
                } else {
                    cur = it->second;
                }
            }
            if (nodes[cur].pattern < 0) nodes[cur].pattern = n_patterns++;
        }
    }
};

// thrown when the pattern is a valid regex with no grammar equivalent
struct unsupported_pattern : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// thrown when the pattern is not a valid regex
struct invalid_pattern : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The character at `pos` of a regular expression, outside a class or in one.
PatternChar pattern_char(const std::string& pattern, size_t pos, bool in_class) {
    if (pattern[pos] != '\\') {
        const std::vector<uint32_t> points = utf8_points(pattern.substr(pos, 4));
        if (points.empty()) throw unsupported_pattern("invalid UTF-8");
        const std::string text = cpt_to_utf8(points[0]);
        return {points[0], gbnf_escape_ctl(text), text.size()};
    }
    if (pos + 1 == pattern.size()) throw unsupported_pattern("its last '$' is escaped");
    const char c = pattern[pos + 1];
    if (!in_class && escaped_in_regexps_but_not_in_literals(c)) return {(uint32_t) c, std::string(1, c), 2};
    const size_t length = gbnf_escape_length(pattern, pos);
    if (length == 0) throw unsupported_pattern("unsupported escape: " + pattern.substr(pos, 2));
    const uint32_t point = length > 2 ? (uint32_t) std::stoul(pattern.substr(pos + 2, length - 2), nullptr, 16)
                           : c == 't' ? '\t' : c == 'n' ? '\n' : c == 'r' ? '\r' : (uint32_t) c;
    return {point, pattern.substr(pos, length), length};
}

}  // namespace

std::string gbnf_format_literal(const std::string& literal) {
    std::string escaped;
    for (char c : literal) {
        switch (c) {
            case '\r': escaped += "\\r"; break;
            case '\n': escaped += "\\n"; break;
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            default: escaped += gbnf_escape_ctl(std::string(1, c));
        }
    }
    return "\"" + escaped + "\"";
}

struct SchemaConverter::Impl {
    std::map<std::string, std::string> rules;
    std::vector<std::string> begun;   // the rules named before their text, which may name them: the innermost last
    // The $refs of the documents that define them alike share their rules; a document with another definition of one
    // has rules of its own.
    struct Definitions {
        std::map<std::string, std::string> texts;   // $ref -> its target's JSON
        std::map<std::string, std::string> rules;   // $ref -> its rule, once begun
    };
    std::list<Definitions> definitions;
    Definitions* refs = nullptr;   // of the document being converted
    std::vector<std::string> errors;
    std::vector<std::string> warnings;

    Impl() { rules["space"] = kSpaceRule; }

    // The name, or the first of it with a number, that `fits`.
    template <class F>
    static std::string numbered(const std::string& name, F&& fits) {
        std::string out = name;
        for (int i = 0; !fits(out); ++i) out = name + std::to_string(i);
        return out;
    }
    bool is_begun(const std::string& name) const { return std::find(begun.begin(), begun.end(), name) != begun.end(); }

    std::string add_rule(const std::string& name, const std::string& rule) {
        const std::string key = numbered(sanitize(name), [&](const std::string& n) {
            const auto it = rules.find(n);
            // the text of the rule begun last comes under its name; the rules it holds have longer ones
            return it != rules.end() ? it->second == rule : !is_begun(n) || begun.back() == n;
        });
        rules[key] = rule;
        return key;
    }

    // Adds the rules of a schema that may hold itself: `rule` has the name before `write` writes the text under it.
    template <class F>
    void begin_rule(const std::string& name, std::string& rule, F&& write) {
        const std::string own = numbered(name, [&](const std::string& n) { return rules.find(n) == rules.end() && !is_begun(n); });
        rule = own;
        begun.push_back(own);
        rule = write(own);
        begun.pop_back();
    }

    std::string add_primitive(const std::string& name, const BuiltinRule& rule) {
        auto n = add_rule(name, rule.content);
        for (const auto& dep : rule.deps) {
            auto it = primitive_rules().find(dep);
            if (it == primitive_rules().end()) {
                it = string_format_rules().find(dep);
                if (it == string_format_rules().end()) {
                    errors.push_back("Rule " + dep + " not known");
                    continue;
                }
            }
            if (rules.find(dep) == rules.end()) add_primitive(dep, it->second);
        }
        return n;
    }

    std::string prim(const std::string& name) { return add_primitive(name, primitive_rules().at(name)); }

    std::string generate_union_rule(const std::string& name, const std::vector<SchemaPtr>& alt_schemas) {
        std::vector<std::string> rs;
        rs.reserve(alt_schemas.size());
        for (size_t i = 0; i < alt_schemas.size(); i++) {
            char type;
            if (!one_type(branches(*alt_schemas[i]), type)) continue;   // no value is valid under it
            const size_t known = errors.size();
            std::string rule = visit(*alt_schemas[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i));
            if (rule.empty()) errors.resize(known);   // nor is one here
            else rs.push_back(std::move(rule));
        }
        return rs.empty() ? no_value(name) : join(rs, " | ");
    }

    std::string visit_pattern(const std::string& pattern, const std::string& name) {
        auto rules_snapshot = rules;
        try {
            return pattern_to_rule(pattern, name);
        } catch (const unsupported_pattern& err) {
            rules = std::move(rules_snapshot);
            warnings.push_back("pattern " + pattern + " is not supported (" + err.what() + "), accepting any string");
            return add_rule(name, add_primitive("string", primitive_rules().at("string")));
        } catch (const invalid_pattern& err) {
            rules = std::move(rules_snapshot);
            errors.push_back("Invalid pattern " + pattern + ": " + err.what());
            return name;
        }
    }

    std::string pattern_to_rule(const std::string& pattern, const std::string& name) {
        if (pattern.length() < 2 || pattern.front() != '^' || pattern.back() != '$') {
            throw unsupported_pattern("not anchored with '^' and '$'");
        }
        std::string sub_pattern = pattern.substr(1, pattern.length() - 2);
        std::unordered_map<std::string, std::string> sub_rule_ids;

        size_t i = 0;
        size_t length = sub_pattern.length();
        int paren_depth = 0;

        using literal_or_rule = std::pair<std::string, bool>;
        auto to_rule = [&](const literal_or_rule& ls) {
            auto is_literal = ls.second;
            auto s = ls.first;
            return is_literal ? "\"" + s + "\"" : s;
        };
        const auto char_rule = [&](const CharClass& chars, const std::string& body) {
            return chars.escaped() ? add_rule(name + "-char", json_char_class(chars, body)) : (chars.negated ? "[^" : "[") + body + "]";
        };
        std::function<literal_or_rule()> transform = [&]() -> literal_or_rule {
            std::vector<literal_or_rule> seq;

            // Joins the sequence, merging consecutive literals together.
            auto join_seq = [&]() {
                std::vector<literal_or_rule> ret;

                std::string literal;
                auto flush_literal = [&]() {
                    if (literal.empty()) return false;
                    ret.emplace_back(literal, true);
                    literal.clear();
                    return true;
                };

                for (const auto& item : seq) {
                    auto is_literal = item.second;
                    if (is_literal) {
                        literal += item.first;
                    } else {
                        flush_literal();
                        ret.push_back(item);
                    }
                }
                flush_literal();

                std::vector<std::string> results;
                results.reserve(ret.size());
                for (const auto& item : ret) results.push_back(to_rule(item));
                return std::make_pair(join(results, " "), false);
            };

            while (i < length) {
                char c = sub_pattern[i];
                if (c == '.') {
                    seq.emplace_back(add_rule("dot", json_char_class({true, {{'\n', '\n'}, {'\r', '\r'}}}, "\\x0A\\x0D")), false);
                    i++;
                } else if (c == '(') {
                    i++;
                    if (i < length && sub_pattern[i] == '?') {
                        if (i + 1 < length && sub_pattern[i + 1] == ':') {
                            i += 2;   // skip "?:" for non-capturing group, treat as regular group
                        } else {
                            // lookaround, named group, inline flags, ...
                            throw unsupported_pattern("unsupported group syntax");
                        }
                    }
                    paren_depth++;
                    if (paren_depth > kMaxPatternDepth) throw unsupported_pattern("pattern nesting too deep");
                    seq.emplace_back("(" + to_rule(transform()) + ")", false);
                } else if (c == ')') {
                    i++;
                    if (paren_depth == 0) throw invalid_pattern("unbalanced parentheses");
                    paren_depth--;
                    return join_seq();
                } else if (c == '^' || c == '$') {
                    throw unsupported_pattern("anchor inside the pattern");
                } else if (c == '[') {
                    CharClass chars;
                    std::string body;
                    i++;
                    if (i < length && sub_pattern[i] == '^') {
                        chars.negated = true;
                        i++;
                    }
                    while (i < length && sub_pattern[i] != ']') {
                        const PatternChar low = pattern_char(sub_pattern, i, true);
                        body += low.text;
                        i += low.length;
                        chars.ranges.emplace_back(low.point, low.point);
                        if (i + 1 < length && sub_pattern[i] == '-' && sub_pattern[i + 1] != ']') {
                            const PatternChar high = pattern_char(sub_pattern, i + 1, true);
                            body += "-" + high.text;
                            i += 1 + high.length;
                            chars.ranges.back().second = high.point;
                        }
                    }
                    if (i >= length) throw invalid_pattern("unterminated character class");
                    i++;
                    if (body.empty() && !chars.negated) throw unsupported_pattern("empty character class");
                    seq.emplace_back(char_rule(chars, body), false);
                } else if (c == '|') {
                    seq.emplace_back("|", false);
                    i++;
                } else if (c == '*' || c == '+' || c == '?') {
                    if (seq.empty()) throw invalid_pattern("nothing to repeat");
                    seq.back() = std::make_pair(to_rule(seq.back()) + c, false);
                    i++;
                } else if (c == '{') {
                    std::string curly_brackets = std::string(1, c);
                    i++;
                    while (i < length && sub_pattern[i] != '}') {
                        curly_brackets += sub_pattern[i];
                        i++;
                    }
                    if (i >= length) throw unsupported_pattern("unterminated curly brackets");
                    curly_brackets += '}';
                    i++;
                    auto nums = split(curly_brackets.substr(1, curly_brackets.length() - 2), ",");
                    int min_times = 0;
                    int max_times = (std::numeric_limits<int>::max)();
                    if (nums.size() != 1 && nums.size() != 2) {
                        throw unsupported_pattern("wrong number of values in curly brackets");
                    }
                    try {
                        if (nums.size() == 1) {
                            min_times = max_times = std::stoi(nums[0]);
                        } else {
                            if (!nums[0].empty()) min_times = std::stoi(nums[0]);
                            if (!nums[1].empty()) max_times = std::stoi(nums[1]);
                        }
                    } catch (const std::logic_error&) {
                        throw unsupported_pattern("invalid number in curly brackets");
                    }
                    if (min_times < 0 || max_times < 0) throw unsupported_pattern("a negative number in curly brackets");
                    if (min_times > max_times) throw invalid_pattern("a repetition's minimum is above its maximum");
                    if (seq.empty()) throw invalid_pattern("nothing to repeat");
                    auto& last = seq.back();
                    auto& sub = last.first;
                    auto sub_is_literal = last.second;

                    if (!sub_is_literal) {
                        std::string& sub_id = sub_rule_ids[sub];
                        if (sub_id.empty()) {
                            sub_id = add_rule(name + "-" + std::to_string(sub_rule_ids.size()), sub);
                        }
                        sub = sub_id;
                    }
                    seq.back().first = build_repetition(sub_is_literal ? "\"" + sub + "\"" : sub, min_times, max_times, "");
                    seq.back().second = false;
                } else if (non_literal(c)) {   // a stray ']' or '}'
                    throw unsupported_pattern(std::string("unsupported character: ") + c);
                } else {
                    std::string literal;
                    while (i < length && !non_literal(sub_pattern[i])) {
                        const PatternChar next = pattern_char(sub_pattern, i, false);
                        const size_t end = i + next.length;
                        // a repetition is of the last character alone
                        if (!literal.empty() && end < length && std::string_view("*+?{").find(sub_pattern[end]) != std::string_view::npos) break;
                        if (json_escapes(next.point)) {
                            if (!literal.empty()) break;
                            seq.emplace_back(char_rule({false, {{next.point, next.point}}}, next.text), false);
                            i = end;
                            break;
                        }
                        literal += next.text;
                        i = end;
                    }
                    if (!literal.empty()) seq.emplace_back(literal, true);
                }
            }
            return join_seq();
        };

        auto rule = to_rule(transform());
        if (paren_depth != 0) throw invalid_pattern("unbalanced parentheses");

        return add_rule(name, "\"\\\"\" (" + rule + ") \"\\\"\"");
    }

    // A rule that matches a JSON string that is none of the provided strings.
    std::string not_strings(const std::vector<std::string>& strings) {
        for (const std::string& s : strings) {
            const size_t length = utf8_points(s).size();
            if (length <= kMaxKeyLength) continue;
            errors.push_back("a property name of " + std::to_string(length) + " characters beside additionalProperties, " + std::to_string(kMaxKeyLength) + " are the most");
            return "";
        }
        Trie trie(strings);

        std::string char_rule = prim("char");
        std::ostringstream out;
        // what may follow the text of `idx`: a character that leaves the strings, or one that goes on along them
        std::function<void(size_t)> walk = [&](size_t idx) {
            const auto& node = trie.nodes[idx];
            std::string rejects, escapes = "\"\\bfnrt";
            for (const auto& kv : node.children) {
                const std::string c = cpt_to_utf8(kv.first), quoted = JsonValue::quote(c), json = quoted.substr(1, quoted.size() - 2);
                if (json == c) {
                    rejects += gbnf_escape_class(c);
                    out << "[" << gbnf_escape_class(c) << "]";
                } else {   // written as an escape
                    out << gbnf_format_literal(json);
                    if (json.size() == 2) escapes.erase(escapes.find(json[1]), 1);
                }
                const auto& child = trie.nodes[kv.second];
                if (!child.children.empty()) {
                    out << " (";
                    walk(kv.second);
                    out << (child.pattern < 0 ? ")? | " : ") | ");
                } else {
                    out << " " << char_rule << "+ | ";
                }
            }
            out << "([^\"\\\\\\x7F\\x00-\\x1F" << rejects << "] | [\\\\] (";
            if (!escapes.empty()) out << "[" << gbnf_escape_class(escapes) << "] | ";
            out << "\"u\" [0-9a-fA-F]{4})) " << char_rule << "*";
        };
        out << "[\"] ( ";
        walk(0);
        out << (trie.nodes[0].pattern < 0 ? " )? [\"]" : " ) [\"]");
        return out.str();
    }

    std::string resolve_ref(const SchemaNode& schema) {
        const auto [known, first] = refs->rules.try_emplace(schema.ref);
        if (first) begin_rule("ref" + sanitize(schema.ref.substr(1)), known->second, [&](const std::string& own) { return visit(*schema.target, own); });
        return known->second;
    }

    std::string add_document(const SchemaDocument& doc, const std::string& name) {
        const auto alike = [&](const Definitions& d) {
            return std::all_of(doc.texts.begin(), doc.texts.end(), [&](const auto& t) {
                const auto it = d.texts.find(t.first);
                return it == d.texts.end() || it->second == t.second;
            });
        };
        auto it = std::find_if(definitions.begin(), definitions.end(), alike);
        if (it == definitions.end()) it = definitions.emplace(it);
        it->texts.insert(doc.texts.begin(), doc.texts.end());
        refs = &*it;
        all_of_rules.clear();
        made.clear();
        return visit(*doc.root, name);
    }

    size_t max_permute = 0;   // an object's members in any order; 0: as declared

    std::string any_order(const std::string& name, const std::vector<std::string>& required, const std::vector<std::string>& optional,
                          const std::string& sep, size_t permute) {
        const std::string gap = sep.empty() ? " " : " " + sep + " ";
        const std::string opt = optional.empty() ? "" : add_rule(name + "-opt", join(optional, " | "));
        const std::string rest = opt.empty() ? "" : " (" + gap + opt + ")*";
        const size_t n = required.size();
        if (n == 0) return opt.empty() ? "" : "(" + opt + rest + ")?";
        std::string base = sanitize(name + "-left");   // the rules name each other before they exist: no other rule may have the name
        const auto taken = [&] { return std::any_of(rules.begin(), rules.end(), [&](const auto& r) { return r.first.compare(0, base.size(), base) == 0; }); };
        while (taken()) base += "-";
        const auto member = [&](size_t i, size_t next) { return required[i] + (next ? gap + base + std::to_string(next) : rest); };
        const auto add = [&](size_t id, std::vector<std::string> alts) {
            if (!opt.empty()) alts.push_back(opt + gap + base + std::to_string(id));
            add_rule(base + std::to_string(id), join(alts, " | "));
        };
        if (n > permute) {   // `id`: how many are still to write
            for (size_t id = 1; id <= n; ++id) add(id, {member(n - id, id - 1)});
            return base + std::to_string(n);
        }
        const size_t all = ((size_t) 1 << n) - 1;   // `id`: the set still to write
        for (size_t id = 1; id <= all; ++id) {
            std::vector<std::string> alts;
            for (size_t i = 0; i < n; ++i)
                if (id >> i & 1) alts.push_back(member(i, id & ~((size_t) 1 << i)));
            add(id, std::move(alts));
        }
        return base + std::to_string(all);
    }

    std::string build_object_rule(const std::vector<std::pair<std::string, const SchemaNode*>>& properties,
                                  const std::unordered_set<std::string>& required, const std::string& name,
                                  const SchemaNode* additional_properties) {
        std::vector<std::string> required_props;
        std::vector<std::string> optional_props;
        std::unordered_map<std::string, std::string> prop_kv_rule_names;
        std::vector<std::string> prop_names;
        for (const auto& kv : properties) {
            const auto& prop_name = kv.first;
            const auto& prop_schema = kv.second;

            std::string prop_rule_name = visit(*prop_schema, name + (name.empty() ? "" : "-") + prop_name);
            prop_kv_rule_names[prop_name] = add_rule(name + (name.empty() ? "" : "-") + prop_name + "-kv",
                                                     gbnf_format_literal(JsonValue::quote(prop_name)) + " space \":\" space " + prop_rule_name);
            if (required.find(prop_name) != required.end()) {
                required_props.push_back(prop_name);
            } else {
                optional_props.push_back(prop_name);
            }
            prop_names.push_back(prop_name);
        }
        if (additional_properties) {
            std::string sub_name = name + (name.empty() ? "" : "-") + "additional";
            std::string value_rule = additional_properties->kind != SchemaNode::Any
                                         ? visit(*additional_properties, sub_name + "-value")
                                         : prim("value");

            auto key_rule = prop_names.empty() ? prim("string") : add_rule(sub_name + "-k", not_strings(prop_names));
            std::string kv_rule = add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
            prop_kv_rule_names["*"] = kv_rule;
            optional_props.push_back("*");
        }

        if (required_props.empty() && optional_props.empty()) return "\"{\" space \"}\"";

        if (max_permute > 0) {
            for (auto* props : {&required_props, &optional_props})
                for (std::string& p : *props) p = prop_kv_rule_names[p];
            return "\"{\" space " + any_order(name + (name.empty() ? "" : "-") + "members", required_props, optional_props, "\",\" space", max_permute) +
                   " space \"}\"";
        }

        std::string rule = "\"{\" space ";
        for (size_t i = 0; i < required_props.size(); i++) {
            if (i > 0) rule += " \",\" space ";
            rule += prop_kv_rule_names[required_props[i]];
        }

        if (!optional_props.empty()) {
            rule += " (";
            if (!required_props.empty()) rule += " \",\" space ( ";

            // from the last one back: the rule text when it is the first one written, and when others may be before it
            std::vector<std::string> first(optional_props.size());
            std::string after;
            for (size_t i = optional_props.size(); i-- > 0;) {
                const std::string& k = optional_props[i];
                const std::string kv = prop_kv_rule_names[k], comma_ref = "( \",\" space " + kv + " )";
                const std::string rest = after.empty() ? "" : " " + add_rule(name + (name.empty() ? "" : "-") + k + "-rest", after);
                first[i] = kv + (k == "*" ? " " + comma_ref + "*" : "") + rest;
                after = comma_ref + (k == "*" ? "*" : "?") + rest;
            }
            rule += join(first, " | ");
            if (!required_props.empty()) rule += " )";
            rule += " )?";
        }

        rule += " space \"}\"";
        return rule;
    }

    static std::string generate_constant_rule(const JsonValue& value) { return gbnf_format_literal(value.dump()); }

    std::string visit_primitive(const std::string& rule_name, const std::string& type) {
        return add_primitive(rule_name == "root" ? "root" : type, primitive_rules().at(type));
    }

    using Parts = std::vector<const SchemaNode*>;
    std::map<Parts, std::string> all_of_rules;   // the branches of an allOf -> its rule, once begun
    std::map<std::pair<SchemaNode::Kind, Parts>, SchemaPtr> made;

    // The AllOf or AnyOf of `parts`, the same node each time.
    const SchemaNode* make(SchemaNode::Kind kind, const Parts& parts) {
        SchemaPtr& node = made[{kind, parts}];
        if (!node) {
            node = std::make_unique<SchemaNode>();
            node->kind = kind;
            for (const SchemaNode* part : parts) {
                node->children.push_back(std::make_unique<SchemaNode>());
                node->children.back()->kind = SchemaNode::Ref;
                node->children.back()->target = part;
            }
        }
        return node.get();
    }

    // The branches of an allOf, through $refs and the allOfs inside it, each once. A schema that says nothing is none.
    static Parts branches(const SchemaNode& all_of) {
        Parts out, todo{&all_of};
        std::unordered_set<const SchemaNode*> seen;
        while (!todo.empty()) {
            const SchemaNode* s = todo.back();
            todo.pop_back();
            if ((s->kind == SchemaNode::Any && s->required.empty()) || !seen.insert(s).second) continue;
            if (s->kind == SchemaNode::Ref) todo.push_back(s->target);
            else if (s->kind != SchemaNode::AllOf) out.push_back(s);
            else for (auto child = s->children.rbegin(); child != s->children.rend(); ++child) todo.push_back(child->get());
        }
        return out;
    }

    static char type_of(const JsonValue& v) { return "nbdsao"[(int) v.type]; }
    // The JSON type of a schema's values, as a letter; 0: of several.
    static char type_of(const SchemaNode& s) {
        switch (s.kind) {
            case SchemaNode::Null: return 'n';
            case SchemaNode::Boolean: return 'b';
            case SchemaNode::Number: case SchemaNode::Integer: return 'd';
            case SchemaNode::String: return 's';
            case SchemaNode::Array: case SchemaNode::Tuple: return 'a';
            case SchemaNode::Object: return 'o';
            case SchemaNode::Const: case SchemaNode::Enum: {
                const char t = type_of(s.values.at(0));
                return std::all_of(s.values.begin(), s.values.end(), [&](const JsonValue& v) { return type_of(v) == t; }) ? t : '\0';
            }
            default: return 0;
        }
    }
    static bool any_array(const SchemaNode& s) {
        return s.kind == SchemaNode::Array && s.items->kind == SchemaNode::Any && s.min_items == 0 && s.max_items < 0;
    }
    static bool any_object(const SchemaNode& s) {
        return s.kind == SchemaNode::Object && s.properties.empty() && s.additional_properties && s.additional_properties->kind == SchemaNode::Any;
    }
    // The type that all the parts have, 0 for any of several; false when two have different ones.
    static bool one_type(const Parts& parts, char& type) {
        type = 0;
        for (const SchemaNode* part : parts) {
            const char t = type_of(*part);
            if (t && type && t != type) return false;
            if (t) type = t;
        }
        return true;
    }

    // The rule of a schema without a value is "".
    std::string no_value(const std::string& name) {
        errors.push_back("allOf of " + (name.empty() ? "the root" : name) + ": no value is valid under every branch");
        return "";
    }

    // The rule of the values valid under every part, none of them a $ref or an allOf. Where one rule cannot hold two at
    // once it takes more than both do: the first of two patterns, unions or arrays counts, the values of an enum are held
    // to the others' type alone, and the members of a union's alternatives may be mixed.
    std::string visit_parts(const Parts& parts, const std::string& name) {
        if (parts.size() == 1) return visit(*parts[0], name);
        char type = 0;
        if (!one_type(parts, type)) return no_value(name);

        Parts listed, unions, plain, rest;
        bool names = false, objects = false;   // required members named by the parts out of `rest`; objects in it
        for (const SchemaNode* part : parts) {
            if (part->kind == SchemaNode::Enum || part->kind == SchemaNode::Const) listed.push_back(part);
            else if (part->kind == SchemaNode::AnyOf) unions.push_back(part);
            else plain.push_back(part);
            if (part->kind == SchemaNode::Any || any_object(*part) || any_array(*part)) {
                names = names || !part->required.empty();
            } else {
                objects = objects || part->kind == SchemaNode::Object;
                rest.push_back(part);
            }
        }
        if (!listed.empty()) {
            std::vector<std::string> values;
            for (const JsonValue& v : listed[0]->values) {
                const std::string text = generate_constant_rule(v);
                const bool in_all = std::all_of(listed.begin() + 1, listed.end(), [&](const SchemaNode* l) {
                    return std::any_of(l->values.begin(), l->values.end(), [&](const JsonValue& w) { return generate_constant_rule(w) == text; });
                });
                if (in_all && (!type || type_of(v) == type)) values.push_back(text);
            }
            return values.empty() ? no_value(name) : add_rule(rule_name_of(name), "(" + join(values, " | ") + ")");
        }
        // any value, any object and any array say no more than the others, but for the members an object must have
        if (rest.empty()) {
            const auto typed = std::find_if(parts.begin(), parts.end(), [](const SchemaNode* p) { return type_of(*p) != 0; });
            return visit(typed == parts.end() ? *parts[0] : **typed, name);
        }
        if (rest.size() < parts.size() && !(names && objects)) return visit_parts(rest, name);
        if (type == 'o' || type == 0) return visit_objects(parts, name);
        if (!unions.empty()) {   // the alternatives of the first, each with the other parts
            Parts alts;
            for (const auto& alt : unions[0]->children) {
                Parts both{alt.get()};
                both.insert(both.end(), plain.begin(), plain.end());
                alts.push_back(make(SchemaNode::AllOf, both));
            }
            return visit(*make(SchemaNode::AnyOf, alts), name);
        }
        if (type != 's' && std::none_of(plain.begin(), plain.end(), [](const SchemaNode* p) { return p->kind == SchemaNode::Integer; })) return visit(*plain[0], name);
        SchemaNode all;   // the tighter of the bounds of strings, or of integers
        all.kind = type == 's' ? SchemaNode::String : SchemaNode::Integer;
        for (const SchemaNode* part : plain) {
            if (all.pattern.empty()) all.pattern = part->pattern;
            if (all.format == SchemaNode::FormatNone) all.format = part->format;
            all.min_length = std::max(all.min_length, part->min_length);
            if (part->max_length >= 0 && (all.max_length < 0 || part->max_length < all.max_length)) all.max_length = part->max_length;
            if (part->minimum && (!all.minimum || *part->minimum > *all.minimum)) all.minimum = part->minimum;
            if (part->maximum && (!all.maximum || *part->maximum < *all.maximum)) all.maximum = part->maximum;
        }
        if ((all.max_length >= 0 && all.min_length > all.max_length) || (all.minimum && all.maximum && *all.minimum > *all.maximum)) return no_value(name);
        return visit(all, name);
    }

    // The members of every object, a name once; those of a union's alternatives are optional. Any others that an object
    // names a schema for are of them all, unless one allows none; that one still takes the members the others name.
    std::string visit_objects(const Parts& parts, const std::string& name) {
        std::unordered_set<std::string> required;
        std::vector<std::pair<std::string, const SchemaNode*>> properties;
        std::unordered_map<std::string, size_t> at;
        const auto add = [&](const std::string& prop, const SchemaNode* schema) {
            const auto [known, first] = at.emplace(prop, properties.size());
            if (first) properties.emplace_back(prop, schema);
            else properties[known->second].second = make(SchemaNode::AllOf, {properties[known->second].second, schema});
        };
        const SchemaNode* object = nullptr;
        Parts others;
        bool closed = false;
        for (const SchemaNode* part : parts) {
            if (part->kind == SchemaNode::Object && !object) object = part;
            if (part->additional_properties && !any_object(*part)) others.push_back(part->additional_properties.get());
            closed = closed || part->closed;
            required.insert(part->required.begin(), part->required.end());
            for (const auto& prop : part->properties) add(prop.name, prop.schema.get());
            std::vector<std::string> names;
            std::unordered_map<std::string, Parts> either;
            for (const auto& alt : part->children)
                for (const SchemaNode* branch : branches(*alt))
                    for (const auto& prop : branch->properties) {
                        Parts& schemas = either[prop.name];
                        if (schemas.empty()) names.push_back(prop.name);
                        schemas.push_back(prop.schema.get());
                    }
            for (const std::string& prop : names) {
                const Parts& schemas = either.at(prop);
                add(prop, schemas.size() == 1 ? schemas[0] : make(SchemaNode::AnyOf, schemas));
            }
        }
        if (properties.empty() && (others.empty() || (others.size() == 1 && !closed))) return visit(object ? *object : *parts[0], name);
        const SchemaNode* additional = closed || others.empty() ? nullptr : make(SchemaNode::AllOf, others);
        char type;
        if (additional && !one_type(branches(*additional), type)) additional = nullptr;   // no value is valid under it
        return add_rule(rule_name_of(name), build_object_rule(properties, required, name, additional));
    }

    std::string visit_all_of(const SchemaNode& schema, const std::string& name) {
        const Parts parts = branches(schema);
        const std::string rule_name = sanitize(rule_name_of(name));
        if (parts.empty()) return add_rule(rule_name, prim("value"));
        const auto [known, first] = all_of_rules.try_emplace(parts);
        if (!first) return known->second.empty() ? no_value(name) : known->second;
        if (!begun.empty() && begun.back() == rule_name) {   // the target of a $ref
            known->second = rule_name;
            known->second = visit_parts(parts, name);
        } else {
            begin_rule(rule_name, known->second, [&](const std::string& own) { return visit_parts(parts, own == rule_name ? name : own); });
        }
        return known->second;
    }

    // A rule of a schema under `name`, "" for the root's, keeps clear of the converter's own.
    static std::string rule_name_of(const std::string& name) {
        return is_reserved_name(sanitize(name)) ? name + "-" : name.empty() ? "root" : name;
    }

    int depth = 0;   // of `visit`

    std::string visit(const SchemaNode& schema, const std::string& name) {
        const SchemaLevel level(depth);
        std::string rule_name = rule_name_of(name);
        std::string sub_name = name + (name.empty() ? "" : "-");

        switch (schema.kind) {
            case SchemaNode::Ref:
                return schema.ref.empty() ? visit(*schema.target, name) : add_rule(rule_name, resolve_ref(schema));
            case SchemaNode::AnyOf: {
                const std::string rule = generate_union_rule(name, schema.children);
                return rule.empty() ? "" : add_rule(rule_name, rule);
            }
            case SchemaNode::AllOf:
                return visit_all_of(schema, name);
            case SchemaNode::Const:
                return add_rule(rule_name, generate_constant_rule(schema.values.at(0)));
            case SchemaNode::Enum: {
                std::vector<std::string> enum_values;
                for (const auto& v : schema.values) enum_values.push_back(generate_constant_rule(v));
                return add_rule(rule_name, "(" + join(enum_values, " | ") + ")");
            }
            case SchemaNode::Object: {
                if (any_object(schema)) return add_rule(rule_name, prim("object"));
                std::vector<std::pair<std::string, const SchemaNode*>> properties;
                std::unordered_set<std::string> required;
                for (const auto& prop : schema.properties) {
                    properties.emplace_back(prop.name, prop.schema.get());
                    if (prop.required) required.insert(prop.name);
                }
                return add_rule(rule_name, build_object_rule(properties, required, name, schema.additional_properties.get()));
            }
            case SchemaNode::Tuple: {
                const auto& items = schema.children;
                std::string rule = "\"[\" space ";
                for (size_t i = 0; i < items.size(); i++) {
                    if (i > 0) rule += " \",\" space ";
                    rule += visit(*items[i], sub_name + "tuple-" + std::to_string(i));
                }
                rule += " space \"]\"";
                return add_rule(rule_name, rule);
            }
            case SchemaNode::Array: {
                if (any_array(schema)) return visit_primitive(rule_name, "array");
                std::string item_rule_name = visit(*schema.items, sub_name + "item");
                int max_items = schema.max_items < 0 ? (std::numeric_limits<int>::max)() : schema.max_items;
                return add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, schema.min_items, max_items, "\",\" space") + " space \"]\"");
            }
            case SchemaNode::String: {
                if (!schema.pattern.empty()) return visit_pattern(schema.pattern, rule_name);
                if (schema.format == SchemaNode::FormatUuid) return visit_primitive(rule_name, "uuid");
                if (schema.format != SchemaNode::FormatNone) {
                    std::string prim_name = std::string(schema.format == SchemaNode::FormatDate   ? "date"
                                                        : schema.format == SchemaNode::FormatTime ? "time"
                                                                                                  : "date-time") + "-string";
                    return add_rule(rule_name, add_primitive(prim_name, string_format_rules().at(prim_name)));
                }
                if (schema.min_length > 0 || schema.max_length >= 0) {
                    std::string char_rule = prim("char");
                    int max_len = schema.max_length < 0 ? (std::numeric_limits<int>::max)() : schema.max_length;
                    return add_rule(rule_name, "\"\\\"\" " + build_repetition(char_rule, schema.min_length, max_len) + " \"\\\"\"");
                }
                return visit_primitive(rule_name, "string");
            }
            case SchemaNode::Integer: {
                if (!schema.minimum && !schema.maximum) {
                    return visit_primitive(rule_name, "integer");
                }
                std::stringstream out;
                out << "(";
                build_min_max_int(schema.minimum, schema.maximum, out);
                out << ")";
                return add_rule(rule_name, out.str());
            }
            case SchemaNode::Number:
                return visit_primitive(rule_name, "number");
            case SchemaNode::Boolean:
                return visit_primitive(rule_name, "boolean");
            case SchemaNode::Null:
                return visit_primitive(rule_name, "null");
            case SchemaNode::Any:
                return add_rule(rule_name, prim("value"));
        }
        return "";
    }
};

SchemaConverter::SchemaConverter() : impl_(std::make_shared<Impl>()) {}

std::string SchemaConverter::add_rule(const std::string& name, const std::string& rule) {
    return impl_->add_rule(name, rule);
}

std::string SchemaConverter::add_schema(const std::string& name, const SchemaDocument& doc) {
    return impl_->add_document(doc, name == "root" ? "" : name);
}

void SchemaConverter::members_in_any_order(size_t max_permute) {
    impl_->max_permute = max_permute;
    impl_->definitions.clear();   // their rules have the members in the other order
}

std::string SchemaConverter::any_order(const std::string& name, const std::vector<std::string>& required, const std::vector<std::string>& optional,
                                       const std::string& sep, size_t max_permute) {
    return impl_->any_order(name, required, optional, sep, max_permute);
}

void SchemaConverter::check_errors() {
    if (!impl_->errors.empty()) {
        throw std::invalid_argument("JSON schema conversion failed:\n" + join(impl_->errors, "\n"));
    }
}

std::string SchemaConverter::format_grammar() const {
    std::stringstream ss;
    for (const auto& kv : impl_->rules) ss << kv.first << " ::= " << kv.second << '\n';
    return ss.str();
}

std::string schema_document_to_gbnf(const SchemaDocument& doc) {
    SchemaConverter converter;
    converter.add_schema("root", doc);
    converter.check_errors();
    return converter.format_grammar();
}

}  // namespace granite::program::grammar
