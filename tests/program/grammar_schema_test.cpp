// tests/program/grammar_schema_test.cpp - schema-to-GBNF and the tool-call grammar, checked by running JSON text and
// tool-call text through the parsed grammar.
#include "tool_form_fixture.hpp"
#include "granite/program/grammar/grammar.hpp"
#include "granite/program/grammar/schema.hpp"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

using namespace granite::program::grammar;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static std::shared_ptr<const Grammar> build(const std::string& schema) {
    std::string err;
    std::string gbnf = json_schema_to_gbnf(schema, err);
    if (gbnf.empty()) { std::printf("schema error: %s\n", err.c_str()); return nullptr; }
    auto g = Grammar::parse(gbnf, err);
    if (!g) std::printf("grammar error: %s\n--- grammar ---\n%s\n", err.c_str(), gbnf.c_str());
    return g;
}
static bool ok(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return s.accepting();
}
static bool pre(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return true;
}

static void test_scalars() {
    auto b = build(R"({"type":"boolean"})");
    CHECK(b && ok(b, "true") && ok(b, "false") && !pre(b, "True") && !pre(b, "tru e"));
    auto n = build(R"({"type":"null"})");
    CHECK(n && ok(n, "null") && !pre(n, "None"));
    auto i = build(R"({"type":"integer"})");
    CHECK(i && ok(i, "-12") && ok(i, "0") && !pre(i, "1.") && !pre(i, "01"));
    auto below = build(R"({"type":"integer","maximum":-5})");
    CHECK(below && ok(below, "-5") && ok(below, "-10") && ok(below, "-49") && !ok(below, "-4") && !pre(below, "-0"));
    auto f = build(R"({"type":"number"})");
    CHECK(f && ok(f, "1.5e-3") && ok(f, "-0.25") && !pre(f, "1,5"));
    auto s = build(R"({"type":"string"})");
    CHECK(s && ok(s, "\"a b\\n\\u00e9\"") && !pre(s, "\"a\nb") && !pre(s, "a"));
    auto sl = build(R"({"type":"string","minLength":2,"maxLength":3})");
    CHECK(sl && !ok(sl, "\"a\"") && ok(sl, "\"ab\"") && ok(sl, "\"abc\"") && !pre(sl, "\"abcd"));
    auto d = build(R"({"type":"string","format":"date"})");
    CHECK(d && ok(d, "\"2026-10-21\"") && !pre(d, "\"2026-13"));
    auto u = build(R"({"type":"string","format":"uuid"})");
    CHECK(u && ok(u, "\"123e4567-e89b-12d3-a456-426614174000\"") && !pre(u, "\"123g"));
}

static void test_enum_const() {
    auto e = build(R"({"enum":["red","green",3,null,true]})");
    CHECK(e && ok(e, "\"red\"") && ok(e, "3") && ok(e, "null") && ok(e, "true") && !pre(e, "\"blue") && !pre(e, "4"));
    auto c = build(R"({"const":{"a":[1,"x"]}})");
    CHECK(c && ok(c, "{\"a\":[1,\"x\"]}") && !pre(c, "{\"a\": ["));
    auto t = build(R"({"type":["string","null"]})");
    CHECK(t && ok(t, "null") && ok(t, "\"x\"") && !pre(t, "1"));
    auto a = build(R"({"anyOf":[{"type":"integer"},{"type":"boolean"}]})");
    CHECK(a && ok(a, "5") && ok(a, "false") && !pre(a, "\"x"));
}

static void test_object() {
    auto g = build(R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"tag":{"type":"string"}},"required":["name","age"]})");
    CHECK(g);
    CHECK(ok(g, R"({"name":"a","age":3})"));
    CHECK(ok(g, R"({"name":"a","age":3,"tag":"x"})"));
    CHECK(!ok(g, R"({"name":"a"})"));                                   // age is required
    CHECK(!pre(g, R"({"age":3)"));                                      // order follows the schema
    CHECK(!pre(g, R"({"name":"a","age":"3")"));                         // wrong type
    CHECK(!pre(g, R"({"name":"a","age":3,"extra":1)"));                 // no additional properties
    auto only_opt = build(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}})");
    CHECK(only_opt && ok(only_opt, "{}") && ok(only_opt, R"({"a":1})") && ok(only_opt, R"({"b":2})") &&
          ok(only_opt, R"({"a":1,"b":2})") && !pre(only_opt, R"({"b":2,"a")"));
    auto open = build(R"({"type":"object","additionalProperties":{"type":"integer"}})");
    CHECK(open && ok(open, R"({"x":1,"y":2})") && !pre(open, R"({"x":"1")"));
    auto any = build(R"({"type":"object"})");
    CHECK(any && ok(any, R"({"x":[1,{"y":null}]})"));
}

// The keys an object takes besides its named ones: any JSON string that is none of the names.
static void test_extra_keys() {
    auto g = build(R"({"type":"object","properties":{"a":{"type":"integer"},"abc":{"type":"integer"}},"additionalProperties":{"type":"null"}})");
    const auto key = [&](const char* k) { return ok(g, std::string("{") + k + ":null}"); };
    CHECK(g && key(R"("ab")") && key(R"("abcd")") && key(R"("b")") && key(R"("")") && key(R"("ax")"));
    CHECK(!key(R"("a")") && !key(R"("abc")"));
    CHECK(key(R"("\n")") && key(R"("\"x")") && key(R"("a\u00e9")") && key("\"\xC3\xA9\""));
    CHECK(!key(R"("\")") && !key("\"\n\"") && !key("\"a\n\""));   // every key is a JSON string
    // names of the characters a class gives a meaning, and of the ones JSON escapes
    auto odd = build(R"({"type":"object","properties":{"]":{"type":"integer"},"\\":{"type":"integer"},"^":{"type":"integer"},"!":{"type":"integer"},
                         "-":{"type":"integer"},"0":{"type":"integer"},"\"q":{"type":"integer"},"\n":{"type":"integer"}},"additionalProperties":{"type":"null"}})");
    CHECK(odd);
    for (const char* name : {"]", "\\\\", "^", "!", "-", "0", "\\\"q", "\\n"}) {
        CHECK(ok(odd, std::string("{\"") + name + "\":1}"));
        CHECK(!ok(odd, std::string("{\"") + name + "\":null}"));
        CHECK(ok(odd, std::string("{\"") + name + "x\":null}"));
    }
    CHECK(ok(odd, R"({"#":null})") && ok(odd, R"({"\"":null})") && ok(odd, R"({"\t":null})") && ok(odd, R"({"[":null})"));
    auto empty = build(R"({"type":"object","properties":{"o":{"type":"object","properties":{"":{"type":"integer"}},"additionalProperties":{"type":"null"}}}})");
    CHECK(empty && ok(empty, R"({"o":{"":1,"x":null}})") && !ok(empty, R"({"o":{"":null}})"));
}

// A property whose rule would have the name of one of the converter's own, once its name is made safe.
static void test_reserved_names() {
    for (const char* name : {"date_time", "date time", "date-time", "date_time_string", "decimal_part", "integral part"}) {
        const std::string key = std::string("\"") + name + "\"";
        auto g = build("{\"type\":\"object\",\"properties\":{" + key + R"(:{"type":"string","maxLength":4},"at":{"type":"string","format":"date-time"},"n":{"type":"number"}},"required":[)" +
                       key + R"(,"at","n"]})");
        CHECK(g && ok(g, "{" + key + R"(:"ab","at":"2026-01-02T03:04:05Z","n":1.5})"));
        CHECK(g && !pre(g, "{" + key + R"(:"ab","at":""ab)") && !pre(g, "{" + key + ":\"abcde"));
    }
}

static void test_array_nested() {
    auto a = build(R"({"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3})");
    CHECK(a && ok(a, "[1]") && ok(a, "[1,2,3]") && !ok(a, "[]") && !pre(a, "[1,2,3,4") && !pre(a, "[\"x\""));
    auto free = build(R"({"type":"array"})");
    CHECK(free && ok(free, "[]") && ok(free, "[1,\"a\",[null]]"));
    auto tup = build(R"({"type":"array","prefixItems":[{"type":"integer"},{"type":"string"}]})");
    CHECK(tup && ok(tup, "[1,\"a\"]") && !pre(tup, "[\"a\""));
    auto nested = build(R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"},"ok":{"type":"boolean"}},"required":["id"]}}},"required":["items"]})");
    CHECK(nested && ok(nested, R"({"items":[{"id":1},{"id":2,"ok":true}]})") && !pre(nested, R"({"items":[{"id":1,"ok":1)"));
}

static void test_ref() {
    auto r = build(R"({"$defs":{"pt":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"]}},
        "type":"object","properties":{"a":{"$ref":"#/$defs/pt"},"b":{"$ref":"#/$defs/pt"}},"required":["a"]})");
    CHECK(r && ok(r, R"({"a":{"x":1,"y":2}})") && ok(r, R"({"a":{"x":1,"y":2},"b":{"x":3,"y":4}})") &&
          !pre(r, R"({"a":{"x":1,"y":"2")"));
    // a recursive reference
    auto tree = build(R"({"$ref":"#/definitions/node","definitions":{"node":{"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array","items":{"$ref":"#/definitions/node"}}},"required":["v"]}}})");
    CHECK(tree && ok(tree, R"({"v":1,"kids":[{"v":2},{"v":3,"kids":[{"v":4}]}]})") && !pre(tree, R"({"v":1,"kids":[{"kids")"));
    // `#`, the document itself: a tree of its own kind
    auto self = build(R"({"type":"object","properties":{"tag":{"type":"string","enum":["div","p"]},"kids":{"type":"array","items":{"$ref":"#"}}},"required":["tag","kids"],"additionalProperties":false})");
    CHECK(self && ok(self, R"({"tag":"div","kids":[{"tag":"p","kids":[]},{"tag":"div","kids":[{"tag":"p","kids":[]}]}]})"));
    CHECK(self && !pre(self, R"({"tag":"div","kids":[{"tag":"p","kids":[1)") && !pre(self, R"({"tag":"div","kids":[{"kids")"));
    std::string err;
    CHECK(json_schema_to_gbnf(R"({"$ref":"#/nope"})", err).empty() && !err.empty());
    CHECK(json_schema_to_gbnf(R"({"items":{"$ref":"#nope"}})", err).empty() && err.find("unsupported $ref") != std::string::npos);
    CHECK(json_schema_to_gbnf(R"({"$ref":"#"})", err).empty() && err.find("leads only to itself") != std::string::npos);
    CHECK(json_schema_to_gbnf("{", err).empty());
    // references that lead only to one another
    for (const char* loop : {R"({"$defs":{"a":{"$ref":"#/$defs/a"}},"allOf":[{"$ref":"#/$defs/a"}]})",
                             R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"allOf":[{"type":"object"},{"$ref":"#/$defs/a"}]})",
                             R"({"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/a"}}})"}) {
        CHECK(json_schema_to_gbnf(loop, err).empty() && err.find("leads only to itself") != std::string::npos);
    }
    auto chain = build(R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"type":"integer"}},"$ref":"#/$defs/a"})");
    CHECK(chain && ok(chain, "7"));
}

// Definitions whose names are alike once made safe for a rule, or are the name another rule has: each keeps its own.
static void test_ref_names() {
    for (const auto& [a, b] : {std::pair{"\u7528\u6237", "\u8ba2\u5355"}, std::pair{"A_B", "A-B"}, std::pair{"A_B", "A B"}}) {
        const std::string defs = std::string(R"({"type":"object","properties":{"u":{"$ref":"#/$defs/)") + a + R"("},"o":{"$ref":"#/$defs/)" + b + R"("}},"required":["u","o"],"$defs":{")" +
                                 a + R"(":{"type":"object","properties":{"n":{"type":"string"},"in":{"$ref":"#/$defs/)" + a + R"("}},"required":["n"]},")" + b +
                                 R"(":{"type":"object","properties":{"k":{"type":"integer"},"in":{"$ref":"#/$defs/)" + b + R"("},"u":{"$ref":"#/$defs/)" + a + R"("}},"required":["k"]}}})";
        auto g = build(defs);
        CHECK(g && ok(g, R"({"u":{"n":"x","in":{"n":"y"}},"o":{"k":1,"in":{"k":2},"u":{"n":"z"}}})"));
        CHECK(g && !pre(g, R"({"u":{"n":"x"},"o":{"n")") && !pre(g, R"({"u":{"n":"x"},"o":{"k":1,"in":{"n")") && !pre(g, R"({"u":{"n":"x","in":{"k")"));
    }
    // a property's rule and a definition's, the definition met before its name is written and after
    auto g = build(R"({"type":"object","properties":{"ref-defs-b":{"type":"integer","minimum":5},"x":{"$ref":"#/$defs/b"},"y":{"$ref":"#/$defs/b-c"}},"required":["ref-defs-b","x","y"],
        "$defs":{"b":{"type":"object","properties":{"c":{"type":"integer","minimum":7},"up":{"$ref":"#/$defs/b-c"}},"required":["c"]},
                 "b-c":{"type":"object","properties":{"d":{"type":"boolean"},"b":{"$ref":"#/$defs/b"},"up":{"$ref":"#/$defs/b-c"}},"required":["d"]}}})");
    CHECK(g && ok(g, R"({"ref-defs-b":5,"x":{"c":7,"up":{"d":true,"b":{"c":8},"up":{"d":false}}},"y":{"d":true}})"));
    CHECK(g && !ok(g, R"({"ref-defs-b":5,"x":{"c":4},"y":{"d":true}})") && !pre(g, R"({"ref-defs-b":5,"x":5)") && !pre(g, R"({"ref-defs-b":5,"x":{"c":7},"y":{"c")"));
}

// An allOf takes what every branch takes, whatever the branches are.
static void test_all_of() {
    const std::string defs = R"("$defs":{"S":{"type":"string"},"I":{"type":"integer"},"L":{"type":"array","items":{"type":"integer"}},"N":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "A":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},
        "B":{"allOf":[{"$ref":"#/$defs/A"},{"type":"object","properties":{"b":{"type":"integer"}},"required":["b"]}]}})";
    const auto of = [&](const std::string& schema) { return build("{" + schema + "," + defs + "}"); };
    struct Case { const char* schema; std::vector<const char*> taken, refused; };
    const Case cases[] = {
        // one branch is that branch
        {R"("allOf":[{"$ref":"#/$defs/S"}],"description":"x")", {R"("x")"}, {"1", "{}"}},
        {R"("allOf":[{"$ref":"#/$defs/I"}],"default":3)", {"3"}, {R"("x")", "{}"}},
        {R"("allOf":[{"$ref":"#/$defs/L"}])", {"[1,2]"}, {R"(["x"])", "{}"}},
        {R"("allOf":[{"$ref":"#/$defs/N"}])", {R"("x")", "null"}, {"1", "{}"}},
        {R"("allOf":[{"type":"object","properties":{"a":{"type":"integer"}}}])", {R"({"a":1})", "{}"}, {R"({"a":"x"})"}},
        {R"("allOf":[{"description":"anything"}])", {"1", R"({"a":[null]})"}, {"x"}},
        // the bounds of all, those beside the allOf too
        {R"("type":"string","allOf":[{"minLength":2},{"maxLength":3}])", {R"("ab")", R"("abc")"}, {R"("a")", R"("abcd")", "{}"}},
        {R"("allOf":[{"type":"number"},{"type":"integer","minimum":3},{"type":"integer","maximum":12}])", {"3", "12"}, {"2", "13", "3.5"}},
        {R"("allOf":[{"$ref":"#/$defs/N"},{"type":"string","minLength":2}])", {R"("ab")"}, {R"("a")", "null"}},
        {R"("allOf":[{"enum":["a","b",1]},{"enum":["b",1,"c"]},{"type":"string"}])", {R"("b")"}, {R"("a")", R"("c")", "1"}},
        {R"("type":"integer","allOf":[{"type":"integer","minimum":3}])", {"3"}, {"2", R"("x")"}},
        {R"("type":"array","allOf":[{"$ref":"#/$defs/L"}])", {"[1,2]"}, {R"(["x"])", "{}"}},
        {R"("type":["array","string"],"allOf":[{"$ref":"#/$defs/L"}])", {"[1,2]"}, {R"("x")", R"(["x"])"}},
        {R"("type":["string","integer"],"allOf":[{"enum":["a",null]}])", {R"("a")"}, {"null", "1"}},
        {R"("type":"boolean","allOf":[{"const":true}])", {"true"}, {"false"}},
        {R"("enum":["a","b",1],"allOf":[{"enum":["b",1]},{"type":"string"}])", {R"("b")"}, {R"("a")", "1"}},
        // the members of all: through a base of a base, beside the allOf, and once each
        {R"("allOf":[{"$ref":"#/$defs/B"},{"type":"object","properties":{"c":{"type":"integer"}},"required":["c"]}])",
         {R"({"a":1,"b":2,"c":3})"}, {R"({"c":3})", R"({"a":1,"b":2})"}},
        {R"("type":"object","allOf":[{"$ref":"#/$defs/A"}],"properties":{"c":{"type":"integer"}},"required":["c"])",
         {R"({"a":1,"c":3})"}, {R"({"c":3})", R"({"a":1})"}},
        {R"("type":"object","properties":{"c":{"type":"integer"}},"required":["c"],"allOf":[{"$ref":"#/$defs/A"}])",
         {R"({"c":3,"a":1})"}, {R"({"c":3})", R"({"a":1})"}},
        {R"("allOf":[{"$ref":"#/$defs/A"},{"type":"object","properties":{"a":{"type":"integer","minimum":3},"z":{"type":"null"}}}])",
         {R"({"a":5})", R"({"a":5,"z":null})"}, {R"({"a":2})", R"({"a":5,"a":5})"}},
        {R"("allOf":[{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}},{"required":["b"]}])",
         {R"({"b":1})", R"({"b":1,"a":1})"}, {"{}", R"({"a":1})"}},
        // members that no branch names, where one has a schema for them
        {R"("allOf":[{"$ref":"#/$defs/A"},{"type":"object","additionalProperties":{"type":"string"}}])",
         {R"({"a":1,"x":"y"})", R"({"a":1})"}, {R"({"a":1,"x":2})", R"({"x":"y"})"}},
        {R"("allOf":[{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{"type":"string"}},{"type":"object","properties":{"b":{"type":"null"}},"additionalProperties":{"maxLength":2}}])",
         {R"({"a":1,"b":null,"x":"yz"})"}, {R"({"x":"xyz"})", R"({"x":1})"}},
        {R"("allOf":[{"$ref":"#/$defs/A"},{"type":"object","properties":{"b":{"type":"null"}},"additionalProperties":false},{"type":"object","additionalProperties":{"type":"string"}}])",
         {R"({"a":1,"b":null})"}, {R"({"a":1,"x":"y"})"}},
        {R"("allOf":[{"type":"object","additionalProperties":{"type":"string"}},{"type":"object","additionalProperties":{"maxLength":2}}])",
         {R"({"x":"yz"})", "{}"}, {R"({"x":"xyz"})", R"({"x":1})"}},
        {R"("allOf":[{"type":"object","additionalProperties":{"type":"string"}},{"type":"object","additionalProperties":{"type":"integer"}}])",
         {"{}"}, {R"({"x":"y"})", R"({"x":1})"}},
        {R"("allOf":[{"type":"object","additionalProperties":{"type":"string"}},{"type":"object","additionalProperties":false}])",
         {"{}"}, {R"({"x":"y"})"}},
    };
    for (const Case& c : cases) {
        const auto g = of(c.schema);
        const auto in = of(std::string(R"("type":"object","properties":{"v":{)") + c.schema + R"(}},"required":["v"])");
        for (const char* text : c.taken)
            if (!g || !ok(g, text) || !in || !ok(in, R"({"v":)" + std::string(text) + "}")) { std::printf("FAIL %s refuses %s\n", c.schema, text); ++g_fail; }
        for (const char* text : c.refused)
            if (!g || ok(g, text) || !in || ok(in, R"({"v":)" + std::string(text) + "}")) { std::printf("FAIL %s takes %s\n", c.schema, text); ++g_fail; }
    }
    // a type that holds itself through an allOf
    auto list = build(R"({"$ref":"#/$defs/Node","$defs":{"Node":{"type":"object","properties":{"v":{"type":"integer"},"next":{"allOf":[{"$ref":"#/$defs/Node"}],"description":"x"}},"required":["v"]}}})");
    CHECK(list && ok(list, R"({"v":1,"next":{"v":2,"next":{"v":3}}})") && !pre(list, R"({"v":1,"next":{"next")"));
    auto tree = build(R"({"$ref":"#/$defs/T","$defs":{"T":{"allOf":[{"type":"object","properties":{"v":{"type":"integer"}},"required":["v"]},{"type":"object","properties":{"kids":{"type":"array","items":{"$ref":"#/$defs/T"}}}}]}}})");
    CHECK(tree && ok(tree, R"({"v":1,"kids":[{"v":2,"kids":[]},{"v":3}]})") && !pre(tree, R"({"v":1,"kids":[{"kids")"));
    // branches that no value fits
    std::string err;
    for (const char* none : {R"({"allOf":[{"type":"string"},{"type":"integer"}]})", R"({"allOf":[{"enum":["a"]},{"enum":["b"]}]})",
                             R"({"allOf":[{"type":"string","minLength":3},{"type":"string","maxLength":2}]})", R"({"type":"object","allOf":[{"const":1}]})"}) {
        CHECK(json_schema_to_gbnf(none, err).empty() && err.find("no value is valid under every branch") != std::string::npos);
    }
    CHECK(json_schema_to_gbnf(R"({"allOf":[{"type":"string"},false]})", err).empty() && !err.empty());
}

static const char* kTools = R"([
  {"name":"get_weather","description":"x","parameters":{"type":"object","properties":{
      "city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},
      "unit":{"type":"string","enum":["c","f"]},"tags":{"type":"array","items":{"type":"string"}}},
    "required":["city","metric"]}},
  {"name":"ping","parameters":{"type":"object","properties":{}}},
  {"type":"function","function":{"name":"set_flag","parameters":{"type":"object","properties":{"on":{"type":"boolean"},"note":{}},"required":["on"]}}}
])";

static bool call_ok(const std::shared_ptr<const Grammar>& g, const std::string& t) { return ok(g, t); }

static void test_tools() {
    std::string err;
    std::string gbnf = tool_call_gbnf(kTools, ToolGrammarOptions{}, err);
    CHECK(!gbnf.empty());
    auto g = Grammar::parse(gbnf, err);
    if (!g) std::printf("%s\n%s\n", err.c_str(), gbnf.c_str());
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=get_weather>\n";
    const std::string city = "<parameter=city>\nParis\n</parameter>\n";
    const std::string metric = "<parameter=metric>\ntrue\n</parameter>\n";
    CHECK(call_ok(g, head + city + metric + "</function>\n</tool_call>"));
    CHECK(call_ok(g, head + city + metric + "<parameter=days>\n-3\n</parameter>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, head + city + metric + "<parameter=unit>\nc\n</parameter>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, head + city + metric + "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>"));
    // a string may hold anything but the closing tag, newlines and angle brackets included
    CHECK(call_ok(g, head + "<parameter=city>\nline 1\nline <2> </param </parameter\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    CHECK(!pre(g, head + "<parameter=city>\nab</parameter>"));
    // a boolean must be JSON
    CHECK(!pre(g, head + city + "<parameter=metric>\nTrue"));
    CHECK(!pre(g, head + city + "<parameter=metric>\nyes"));
    CHECK(pre(g, head + city + "<parameter=metric>\ntrue"));
    // an integer must be a number
    CHECK(!pre(g, head + city + "<parameter=days>\n\"3\""));
    // enum values are the listed ones
    CHECK(!pre(g, head + city + metric + "<parameter=unit>\nk"));
    // unknown function and unknown parameter
    CHECK(!pre(g, "<tool_call>\n<function=get_wether>"));
    CHECK(pre(g, "<tool_call>\n<function=get_w"));
    CHECK(!pre(g, head + "<parameter=zip>"));
    // parameters in any order: a required one once, the optional ones anywhere and repeatable
    CHECK(call_ok(g, head + metric + city + "</function>\n</tool_call>"));
    CHECK(call_ok(g, head + metric + city + "<parameter=days>\n2\n</parameter>\n<parameter=unit>\nc\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"));
    CHECK(!call_ok(g, head + city + "</function>\n</tool_call>"));                    // metric is required
    CHECK(!pre(g, head + city + "<parameter=city>"));                                // a required one is written once
    const std::string days = "<parameter=days>\n2\n</parameter>\n";
    CHECK(call_ok(g, head + days + metric + days + city + "</function>\n</tool_call>"));
    CHECK(!call_ok(g, head + days + metric + "</function>\n</tool_call>"));
    CHECK(!pre(g, head + city + metric + city));
    // no parameters, wrapper form, untyped parameter takes free text
    CHECK(call_ok(g, "<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, "<tool_call>\n<function=set_flag>\n<parameter=on>\nfalse\n</parameter>\n<parameter=note>\nhi there\n</parameter>\n</function>\n</tool_call>"));
    // two calls
    CHECK(call_ok(g, "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
    // stays inactive until the trigger
    Triggers tr;
    tr.words = {granite::program::grammar::tool_form().trigger};
    GrammarState s(g, tr);
    CHECK(!s.active());
    CHECK(s.accept("I will check the weather. Let me <call"));
    CHECK(!s.active());
    CHECK(s.accept("<tool_call>"));
    CHECK(s.active());
    CHECK(s.accept("\n<function=ping>\n</function>\n</tool_call>"));
    CHECK(s.accepting());
    // one call only
    ToolGrammarOptions one;
    one.multiple_calls = false;
    auto g1 = Grammar::parse(tool_call_gbnf(kTools, one, err), err);
    CHECK(g1 && ok(g1, "<tool_call>\n<function=ping>\n</function>\n</tool_call>") &&
          !pre(g1, "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n<"));
    // past max_permute the required parameters keep the declared order
    ToolGrammarOptions big;
    big.max_permute = 1;
    auto gb = Grammar::parse(tool_call_gbnf(kTools, big, err), err);
    CHECK(gb && ok(gb, head + city + metric + "</function>\n</tool_call>") && !pre(gb, head + metric) &&
          call_ok(gb, head + days + city + days + metric + days + "</function>\n</tool_call>"));
    CHECK(tool_call_gbnf("[]", ToolGrammarOptions{}, err).empty());
    CHECK(tool_call_gbnf("[{\"parameters\":{}}]", ToolGrammarOptions{}, err).empty());
}

static void test_text_unions() {
    std::string err;
    auto tool = [&](const std::string& param) {
        return Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"p":)" + param +
                                                 R"(},"required":["p"]}}])", ToolGrammarOptions{}, err), err);
    };
    const std::string head = "<tool_call>\n<function=w>\n<parameter=p>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    // anyOf/oneOf of a string and null (a nullable string): raw text, `null` and constraints included
    for (const char* form : {R"({"anyOf":[{"type":"string","minLength":1,"maxLength":1000},{"type":"null"}],"title":"P"})",
                             R"({"oneOf":[{"type":"string"},{"type":"null"}]})",
                             R"({"anyOf":[{"type":"null"},{"type":"string"}]})",
                             R"({"anyOf":[{"type":"string"}]})",
                             R"({"anyOf":[{"type":"string"},{"type":["string","null"]}]})",
                             R"({"allOf":[{"type":"string"}]})"}) {
        auto g = tool(form);
        CHECK(g);
        if (!g) continue;
        CHECK(call_ok(g, head + "notes/diagnostics/x.txt" + tail));
        CHECK(call_ok(g, head + "null" + tail));
        CHECK(call_ok(g, head + "123" + tail));
        CHECK(call_ok(g, head + "nope\nline 2 <b>" + tail));
        CHECK(!pre(g, head + "a</parameter>\n<parameter=q>"));      // the closing tag still ends the value
    }
    // not a plain string: stays the JSON value
    for (const char* form : {R"({"anyOf":[{"type":"string"},{"type":"integer"}]})",
                             R"({"anyOf":[{"type":"integer"},{"type":"null"}]})",
                             R"({"anyOf":[{"type":"string","enum":["a","b"]},{"type":"null"}]})",
                             R"({"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]})",
                             R"({"allOf":[{"type":"string"},{"minLength":1}]})"}) {
        auto g = tool(form);
        CHECK(g);
        if (!g) continue;
        CHECK(!pre(g, head + "notes/x.txt"));
    }
    auto mixed = tool(R"({"anyOf":[{"type":"string"},{"type":"integer"}]})");
    CHECK(mixed && call_ok(mixed, head + "\"x\"" + tail) && call_ok(mixed, head + "5" + tail));
    auto num = tool(R"({"anyOf":[{"type":"integer"},{"type":"null"}]})");
    CHECK(num && call_ok(num, head + "null" + tail) && call_ok(num, head + "7" + tail) && !pre(num, head + "x"));
    // the type-list forms are unchanged
    auto lst = tool(R"({"type":["string","null"]})");
    CHECK(lst && call_ok(lst, head + "notes/x.txt" + tail) && call_ok(lst, head + "null" + tail));
    auto plain = tool(R"({"type":"string"})");
    CHECK(plain && call_ok(plain, head + "notes/x.txt" + tail));
    // a $ref to a nullable string
    auto ref = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"p":{"$ref":"#/$defs/s"}},
        "required":["p"],"$defs":{"s":{"type":"string"}}}}])", ToolGrammarOptions{}, err), err);
    CHECK(ref && call_ok(ref, head + "notes/x.txt" + tail));
    // a $ref to the parameters themselves is a JSON object of them
    auto self = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"p":{"$ref":"#"},"n":{"type":"integer"}},
        "required":["n"]}}])", ToolGrammarOptions{}, err), err);
    CHECK(self && call_ok(self, head + R"({"p":{"n":2},"n":1})" + "\n</parameter>\n<parameter=n>\n3" + tail) && !pre(self, head + R"({"p":{"x")") &&
          !pre(self, head + "notes"));
}

// Parameters sent as a union of objects ({"properties":{},"oneOf":[...]}): the parameters of every variant are allowed,
// the discriminator takes every variant's value, and only what all the variants require stays required.
static void test_union_parameters() {
    std::string err;
    auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"automation","parameters":{"type":"object","properties":{},
        "oneOf":[{"$ref":"#/$defs/view"},{"$ref":"#/$defs/write"}],
        "$defs":{"id":{"type":"string"},
                 "view":{"type":"object","properties":{"mode":{"type":"string","enum":["view"]},
                                                       "id":{"$ref":"#/$defs/id"}},
                         "required":["mode","id"],"additionalProperties":false},
                 "write":{"oneOf":[{"$ref":"#/$defs/create"},{"$ref":"#/$defs/delete"}]},
                 "create":{"type":"object","properties":{"mode":{"type":"string","enum":["create"]},
                                                         "name":{"type":"string"},"every":{"type":"integer"}},
                           "required":["mode","name"],"additionalProperties":false},
                 "delete":{"type":"object","properties":{"mode":{"type":"string","enum":["delete"]},
                                                         "id":{"$ref":"#/$defs/id"}},
                           "required":["mode","id"],"additionalProperties":false}}}}])",
                                           ToolGrammarOptions{}, err), err);
    if (!g) std::printf("union tool grammar error: %s\n", err.c_str());
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=automation>\n";
    const std::string tail = "</function>\n</tool_call>";
    auto par = [](const std::string& k, const std::string& v) {
        return "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
    };
    CHECK(call_ok(g, head + par("mode", "create") + par("name", "Disk check") + par("every", "8") + tail));
    CHECK(call_ok(g, head + par("mode", "view") + par("id", "abc") + tail));
    CHECK(call_ok(g, head + par("mode", "delete") + par("id", "abc") + tail));
    CHECK(!pre(g, head + par("mode", "explode")));          // the discriminator is the union of the variants' values
    CHECK(!pre(g, head + tail));                            // every variant requires mode
    CHECK(!pre(g, head + par("mode", "view") + "<parameter=bogus>"));
    CHECK(!pre(g, head + par("mode", "create") + par("every", "x")));   // a merged parameter keeps its type
}

// Tools and an answer that define one name differently: each is held to its own, at any depth; the definitions that are
// the same have one rule.
static void test_definitions_of_several_schemas() {
    const std::string id = R"({"type":"object","properties":{"id":{"type":"integer"},"sub":{"$ref":"#/$defs/Item"}},"required":["id"]})";
    const std::string name = R"({"type":"object","properties":{"name":{"type":"string"},"sub":{"$ref":"#/$defs/Item"}},"required":["name"]})";
    const auto tool = [](const std::string& tool, const std::string& defs) {
        return "{\"name\":\"" + tool + R"(","parameters":{"type":"object","properties":{"items":{"type":"array","items":{"$ref":"#/$defs/Item"}}},"required":["items"],"$defs":{)" + defs + "}}}";
    };
    const auto holds = [](const std::shared_ptr<const Grammar>& g, const std::string& tool, const std::string& value) {
        return call_ok(g, tool_form().json_args ? "<tool_call>" + tool + R"([ARGS]{"items":)" + value + "}</tool_call>"
                                                : "<tool_call>\n<function=" + tool + ">\n<parameter=items>\n" + value + "\n</parameter>\n</function>\n</tool_call>");
    };
    const auto count = [](const std::string& text, const std::string& what) {
        int n = 0;
        for (size_t at = 0; (at = text.find(what, at)) != std::string::npos; ++at) ++n;
        return n;
    };
    const ToolForm saved = tool_form();
    ToolForm json;
    json.call_open = "<tool_call>";
    json.fn_mid = "[ARGS]";
    json.call_close = "</tool_call>";
    json.json_args = true;
    json.trigger = json.call_open;
    for (const ToolForm& form : {saved, json}) {
        set_tool_form(form);
        std::string err;
        const std::string two = "[" + tool("a", "\"Item\":" + id) + "," + tool("b", "\"Item\":" + name) + "]";
        auto g = Grammar::parse(tool_call_gbnf(two, ToolGrammarOptions{}, err), err);
        CHECK(g && holds(g, "a", R"([{"id":1,"sub":{"id":2}}])") && holds(g, "b", R"([{"name":"x","sub":{"name":"y"}}])"));
        CHECK(g && !holds(g, "a", R"([{"name":"x"}])") && !holds(g, "b", R"([{"id":1}])") && !holds(g, "b", R"([{"name":"x","sub":{"id":1}}])"));
        // the same definition of a name that leads to different ones
        const std::string way = R"("Item":{"type":"object","properties":{"to":{"$ref":"#/$defs/End"}},"required":["to"]},"End":{"type":)";
        g = Grammar::parse(tool_call_gbnf("[" + tool("a", way + "\"integer\"}") + "," + tool("b", way + "\"boolean\"}") + "]", ToolGrammarOptions{}, err), err);
        CHECK(g && holds(g, "a", R"([{"to":1}])") && holds(g, "b", R"([{"to":true}])") && !holds(g, "a", R"([{"to":true}])") && !holds(g, "b", R"([{"to":1}])"));
        // what both tools define alike is written once
        const std::string same = tool_call_gbnf("[" + tool("a", "\"Item\":" + id) + "," + tool("b", "\"Item\":" + id + ",\"Other\":" + name) + "]", ToolGrammarOptions{}, err);
        CHECK(count(same, "\"\\\"id\\\"\"") == 1);
        // an answer keeps the declared order and writes a member once, whatever the tools do with the definition
        ToolGrammarOptions with;
        with.answer_schema = R"({"type":"object","properties":{"items":{"type":"array","items":{"$ref":"#/$defs/Item"}}},"required":["items"],"$defs":{"Item":)" + name + "}}";
        for (const std::string& item : {id, name}) {
            g = Grammar::parse(tool_call_gbnf("[" + tool("a", "\"Item\":" + item) + "]", with, err), err);
            CHECK(g && holds(g, "a", item == id ? R"([{"id":1}])" : R"([{"sub":{"name":"y"},"name":"x"}])"));
            CHECK(g && ok(g, R"({"items":[{"name":"x","sub":{"name":"y"}}]})") && !pre(g, R"({"items":[{"id")") && !pre(g, R"({"items":[{"sub")"));
        }
    }
    set_tool_form(saved);
}

static void test_request() {
    std::string err;
    auto r = grammar_from_request(R"({"kind":"tools","tool_choice":"auto","tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}},{"type":"function","function":{"name":"pong","parameters":{"type":"object","properties":{}}}}]})", err);
    CHECK(r.grammar && err.empty() && r.triggers.words.size() == 1);
    GrammarState s(r.grammar, r.triggers);
    CHECK(!s.active() && s.accept("ok <tool_call>\n<function=ping>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>") && s.accepting());
    CHECK(!s.allows("<tool_call>\n<function=pong>\n<parameter=n>"));
    auto named = grammar_from_request(R"({"kind":"tools","tool_choice":{"type":"function","function":{"name":"pong"}},"tools":[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"pong"}}]})", err);
    GrammarState n(named.grammar, named.triggers);
    CHECK(named.grammar && !n.allows("<tool_call>\n<function=ping>") && n.allows("<tool_call>\n<function=pong>"));
    auto none = grammar_from_request(R"({"kind":"tools","tool_choice":"none","tools":[{"type":"function","function":{"name":"ping"}}]})", err);
    CHECK(!none.grammar && err.empty());
    auto js = grammar_from_request(R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"boolean"}},"required":["a"]}})", err);
    GrammarState j(js.grammar, js.triggers);
    CHECK(js.grammar && j.active() && j.accept("{\"a\":true}") && j.accepting());
    GrammarState j2(js.grammar, js.triggers);
    CHECK(!j2.allows("{\"a\":True"));
    auto jo = grammar_from_request(R"({"kind":"json_object"})", err);
    GrammarState o(jo.grammar, jo.triggers);
    CHECK(jo.grammar && o.accept("{\"x\":[1,{\"y\":null}]}") && o.accepting() && !o.allows("[1]"));
    CHECK(!grammar_from_request(R"({"kind":"nope"})", err).grammar && !err.empty());
    // a JSON format with tools: from the first answer token, tool calls or the JSON value
    err.clear();
    auto both = grammar_from_request(R"({"kind":"json_schema","schema":{"type":"object","properties":{"title":{"type":"string"}},"required":["title"],"additionalProperties":false},"tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]})", err);
    CHECK(both.grammar && err.empty() && !both.triggers.lazy());
    GrammarState b1(both.grammar, both.triggers);
    CHECK(b1.active() && b1.accept("{\"title\":\"Fix the build\"}") && b1.accepting());
    GrammarState b2(both.grammar, both.triggers);
    CHECK(b2.accept("<tool_call>\n<function=ping>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>") && b2.accepting());
    GrammarState b3(both.grammar, both.triggers);
    CHECK(!b3.allows("Sure: {") && !b3.allows("{\"name\":") && !b3.allows("<tool_call>\n<function=pong>"));
    GrammarState b4(both.grammar, both.triggers);
    CHECK(!b4.allows("<tool_call>\n<function=ping>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>{"));
    err.clear();
    auto obj = grammar_from_request(R"({"kind":"json_object","tools":[{"type":"function","function":{"name":"ping"}}]})", err);
    GrammarState o2(obj.grammar, obj.triggers);
    CHECK(obj.grammar && err.empty() && o2.accept("{\"x\":1}") && o2.accepting() && !o2.allows("[1]"));
    CHECK(!grammar_from_request(R"({"kind":"json_object","tools":{}})", err).grammar && !err.empty());
}

// A pattern or an enum string can decode (a "\u0000" JSON escape) to raw control bytes. They must reach the
// grammar text as \xNN escapes: the parser walks the text as a C string, so a raw NUL ends it mid-rule.
static void test_control_escapes() {
    std::string err;
    // a nested-object parameter whose string property has a control-byte character class (pi's interactive_shell)
    std::string gbnf = tool_call_gbnf(R"([
      {"name":"send","parameters":{"type":"object","properties":{
          "cfg":{"type":"object","properties":{
              "input":{"type":"string","pattern":"^[^\u0000-\u001f\u007f;&|`$<>]+$"},
              "k":{"type":"string","enum":["a\u0000b","c"]}},
            "required":["input"]}},
        "required":["cfg"]}}
    ])", ToolGrammarOptions{}, err);
    CHECK(!gbnf.empty() && err.empty());
    CHECK(gbnf.find('\0') == std::string::npos);
    auto g = Grammar::parse(gbnf, err);
    if (!g) std::printf("%s\n--- grammar ---\n%s\n", err.c_str(), gbnf.c_str());
    CHECK(g);
    if (g) {
        const std::string head = "<tool_call>\n<function=send>\n<parameter=cfg>\n";
        CHECK(ok(g, head + R"({"input":"hello world","k":"c"})" + "\n</parameter>\n</function>\n</tool_call>"));
        CHECK(!pre(g, head + R"({"input":"bad|pipe")"));   // the pattern excludes |
    }
    // a schema pattern naming raw control points directly
    auto p = build(R"({"type":"string","pattern":"^[A\u0000]+$"})");
    CHECK(p);
    if (p) {
        CHECK(ok(p, R"("\u0000A")") && ok(p, R"("A")") && !pre(p, R"("x)") && !pre(p, "\"" + std::string(1, '\0')));
    }
    // Grammar::parse says what a raw NUL is instead of "unexpected end of input"
    err.clear();
    CHECK(!Grammar::parse("root ::= \"" + std::string(1, '\0') + "\"", err) && err.find("NUL") != std::string::npos);
}

// The end of the JSON string that starts at `text`'s start, npos when it is none.
static size_t json_string_end(const std::string& text) {
    if (text.empty() || text[0] != '"') return std::string::npos;
    for (size_t i = 1; i < text.size(); ++i) {
        if (text[i] == '"') return i + 1;
        if ((unsigned char) text[i] < 0x20) return std::string::npos;
        if (text[i] != '\\') continue;
        if (++i == text.size()) return std::string::npos;
        if (text[i] == 'u') {
            for (int k = 0; k < 4; ++k)
                if (++i >= text.size() || !std::isxdigit((unsigned char) text[i])) return std::string::npos;
        } else if (!std::strchr("\"\\/bfnrt", text[i])) return std::string::npos;
    }
    return std::string::npos;
}

// A pattern is of the string's characters, its text is JSON: a character that JSON escapes is written as its escape.
static void test_pattern_escapes() {
    struct Case { const char* pattern; std::vector<const char*> taken, refused; };
    const Case cases[] = {   // a refused text is refused where it stops
        {R"(^.*$)", {R"("")", R"("a\"b\\c\té")", R"("\u0022\u005C\u0009")"}, {R"("\n)", R"("\u000a)", R"("\q)", "\"\t"}},
        {R"(^[^,]+$)", {R"("a\"b")", R"("\n\u001F")"}, {R"(",)", R"("a"b)", R"("a\,)"}},
        {R"(^[^"\\]+$)", {R"("a\n")"}, {R"("\")", R"("\\)", R"("\u0022)", R"("\u005c)"}},
        {R"(^[^]$)", {R"("a")", R"("\"")"}, {R"("ab)"}},
        {R"(^[^-a]+$)", {R"("b\"")"}, {R"("-)", R"("a)"}},
        {R"(^a"b$)", {R"("a\"b")"}, {R"("a"b)", R"("ab)"}},
        {R"(^a\\b$)", {R"("a\\b")", R"("a\u005cb")"}, {R"("a\b)", R"("a\"")"}},
        {R"(^\n\u0001+$)", {R"("\n\u0001\u0001")"}, {"\"\n", R"("\n\u0002)"}},
        {R"(^[ -~]+$)", {R"("a\"\\~")"}, {R"("\t)", R"("é)", R"("a"a)"}},
        {R"(^[\\^]+$)", {R"("^\\^")"}, {R"("\")", R"("a)"}},
        {R"(^[\t"]{2}$)", {R"("\t\"")"}, {R"("\n)", R"("\t")"}},
        // a repetition is of one character, of whatever length its text is
        {R"(^a\.?b$)", {R"("ab")", R"("a.b")"}, {R"("b)"}},
        {R"(^caf\u00e9?s$)", {R"("cafs")", R"("cafés")"}, {R"("cafe)"}},
        {R"(^café+$)", {R"("cafééé")"}, {R"("caf")", R"("cafécafé)"}},
        {R"(^ab\"?$)", {R"("ab")", R"("ab\"")"}, {R"("\")"}},
        {R"(^\s\S\w\W\d\D$)", {R"("a\"b")"}, {R"("a"b)", R"("\q)"}},
        {R"(^costs 5\$)", {R"("x\"")"}, {R"("a"b)"}},
    };
    uint32_t seed = 1;
    const auto random = [&](size_t n) { return (seed = seed * 1664525u + 1013904223u) / 65536 % n; };
    std::vector<std::string> chars{"é"};   // what a walk may write
    for (int c = 0; c < 0x80; ++c) chars.push_back(std::string(1, (char) c));
    for (const Case& c : cases) {
        std::string pattern;
        for (const char* t = c.pattern; *t; ++t) pattern += *t == '\\' || *t == '"' ? std::string("\\") + *t : std::string(1, *t);
        const auto g = build(R"({"type":"string","pattern":")" + pattern + "\"}");
        for (const char* text : c.taken)
            if (!g || !ok(g, text)) { std::printf("FAIL %s refuses %s\n", c.pattern, text); ++g_fail; }
        for (const char* text : c.refused)
            if (!g || pre(g, text)) { std::printf("FAIL %s takes %s\n", c.pattern, text); ++g_fail; }
        for (int walk = 0; g && walk < 50; ++walk) {
            GrammarState s(g);
            std::string text;
            while (!s.accepting() && text.size() < 200) {
                std::vector<std::string> next, special;
                for (const std::string& t : chars)
                    if (s.allows(t)) (t == "\"" || t == "\\" ? special : next).push_back(t);
                if (next.empty() && special.empty()) break;
                const auto& from = next.empty() || (!special.empty() && random(3) == 0) ? special : next;
                const std::string& t = from[random(from.size())];
                s.accept(t);
                text += t;
            }
            if (s.accepting() ? json_string_end(text) != text.size() : text.size() < 200) { std::printf("FAIL %s writes %s\n", c.pattern, text.c_str()); ++g_fail; }
        }
    }
}

// A form whose text end has characters of several bytes: the free text is checked by character.
static void test_multibyte_text_end() {
    const std::string bar = "\xef\xbd\x9c";
    ToolForm f = tool_form();
    const ToolForm saved = f;
    f.param_mid_text = f.param_mid_value = ">";
    f.param_close = "</" + bar + "p>\n";
    f.text_end = "</" + bar + "p>";
    set_tool_form(f);
    std::string err;
    auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"c":{"type":"string"}},"required":["c"]}}])",
                                           ToolGrammarOptions{}, err), err);
    set_tool_form(saved);
    if (!g) std::printf("%s\n", err.c_str());
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=w>\n<parameter=c>";
    const std::string end = "</" + bar + "p>\n</function>\n</tool_call>";
    CHECK(call_ok(g, head + "Paris" + end));
    CHECK(call_ok(g, head + "a " + bar + " </ </\xef\xbd\x9d" + end));   // a near match and a neighbour character stay text
}

// A model that writes a newline after its last call too: the turn may end there, and only a form that says so allows it.
static void test_calls_end() {
    const std::string call = "<tool_call>\n<function=w>\n<parameter=c>\nParis\n</parameter>\n</function>\n</tool_call>";
    const ToolForm saved = tool_form();
    for (const char* end : {"", "\n"})
        for (const bool several : {false, true}) {
            ToolForm f = saved;
            f.calls_end = end;
            set_tool_form(f);
            ToolGrammarOptions o;
            o.multiple_calls = several;
            std::string err;
            auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"c":{"type":"string"}},"required":["c"]}}])", o, err), err);
            CHECK(g);
            if (!g) continue;
            CHECK(call_ok(g, call) && call_ok(g, call + "\n") == (*end != 0) && !call_ok(g, call + "\n\n"));
            CHECK(call_ok(g, call + "\n" + call) == several && call_ok(g, call + "\n" + call + "\n") == (several && *end));
        }
    set_tool_form(saved);
}

// Several calls in one block, with a text between two or side by side.
static void test_calls_share_block() {
    const std::string one = "<function=w>\n<parameter=c>\nParis\n</parameter>\n</function>";
    const ToolForm saved = tool_form();
    for (const std::string between : {"\n", ""}) {
        ToolForm f = saved;
        f.calls_share_block = true;
        f.calls_between = between;
        set_tool_form(f);
        std::string err;
        auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"c":{"type":"string"}},"required":["c"]}}])", ToolGrammarOptions{}, err), err);
        CHECK(g);
        if (!g) continue;
        CHECK(call_ok(g, "<tool_call>\n" + one + "\n</tool_call>") && call_ok(g, "<tool_call>\n" + one + between + one + between + one + "\n</tool_call>"));
        CHECK(!call_ok(g, "<tool_call>\n" + one + (between.empty() ? "\n" : "") + one + "\n</tool_call>"));
    }
    set_tool_form(saved);
}

// Boolean schemas: `true` is the empty schema (any value), `false` has no valid value.
static void test_boolean_schemas() {
    std::string err;
    // the nested `true`, as a client writes it for an any-typed value
    const char* kFilters = R"([{"type":"function","function":{"name":"search_metadata","parameters":{"type":"object","properties":{
        "filters":{"type":"array","items":{"type":"object","properties":{"field":{"type":"string"},"value":true},"required":["field","value"]}}},
        "required":["filters"]}}}])";
    std::string gbnf = tool_call_gbnf(kFilters, ToolGrammarOptions{}, err);
    CHECK(!gbnf.empty());
    auto g = Grammar::parse(gbnf, err);
    CHECK(g);
    const std::string head = "<tool_call>\n<function=search_metadata>\n<parameter=filters>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    for (const char* v : {"\"text\"", "12", "-1.5e3", "{\"a\":[1,{\"b\":null}]}", "[1,\"x\",false]", "null", "true", "false"}) {
        CHECK(g && call_ok(g, head + "[{\"field\":\"f\",\"value\":" + v + "}]" + tail));
    }
    CHECK(g && !pre(g, head + "[{\"field\":1"));

    // the same through response_format's grammar request, and with `true` through a $ref
    auto req = grammar_from_request(R"({"kind":"json_schema","schema":{"type":"object","properties":{"v":{"type":"array","items":{"type":"object","properties":{"value":true},"required":["value"]}}},"required":["v"]}})", err);
    CHECK(req.grammar && ok(req.grammar, R"({"v":[{"value":{"x":[null]}},{"value":"s"},{"value":3}]})") && !pre(req.grammar, R"({"v":[{"x")"));
    auto ref = build(R"({"type":"object","properties":{"a":{"$ref":"#/$defs/any"}},"required":["a"],"$defs":{"any":true}})");
    CHECK(ref && ok(ref, R"({"a":[1,"x"]})") && ok(ref, R"({"a":null})"));

    // true at every position, equal to {}
    auto top = build("true");
    CHECK(top && ok(top, "1") && ok(top, "{\"a\":[]}") && ok(top, "\"s\"") && ok(top, "null"));
    auto items = build(R"({"type":"array","items":true})");
    CHECK(items && ok(items, "[1,\"a\",null,{}]") && ok(items, "[]"));
    auto tuple = build(R"({"type":"array","prefixItems":[true,{"type":"integer"}]})");
    CHECK(tuple && ok(tuple, "[\"x\",1]") && !pre(tuple, "[\"x\",\"y"));
    auto addl = build(R"({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":true})");
    CHECK(addl && ok(addl, R"({"a":1,"z":[1,2]})"));
    auto addl_schema = build(R"({"type":"object","additionalProperties":{"type":"integer"}})");
    CHECK(addl_schema && ok(addl_schema, R"({"z":1})") && !pre(addl_schema, R"({"z":"s)"));
    auto alt = build(R"({"anyOf":[true,{"type":"integer"}]})");
    CHECK(alt && ok(alt, "\"x\"") && ok(alt, "3"));
    auto all = build(R"({"allOf":[true,{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}]})");
    CHECK(all && ok(all, R"({"a":1})"));

    // false: an optional property is never written, additionalProperties false is unchanged, items false is the empty array
    auto opt = build(R"({"type":"object","properties":{"a":{"type":"integer"},"b":false},"required":["a"]})");
    CHECK(opt && ok(opt, R"({"a":1})") && !pre(opt, R"({"a":1,"b")"));
    auto none = build(R"({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false})");
    CHECK(none && ok(none, R"({"a":1})") && !pre(none, R"({"a":1,"z")"));
    auto empty = build(R"({"type":"array","items":false})");
    CHECK(empty && ok(empty, "[]") && !pre(empty, "[1"));
    auto closed = build(R"({"type":"array","prefixItems":[{"type":"integer"}],"items":false})");
    CHECK(closed && ok(closed, "[1]") && !pre(closed, "[1,2"));
    auto alt_false = build(R"({"anyOf":[false,{"type":"integer"}]})");
    CHECK(alt_false && ok(alt_false, "3") && !pre(alt_false, "\"x"));
    auto ref_false = build(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"$ref":"#/$defs/no"}},"required":["a"],"$defs":{"no":false}})");
    CHECK(ref_false && ok(ref_false, R"({"a":1})") && !pre(ref_false, R"({"a":1,"b")"));

    // a false that nothing can satisfy is a clear error
    for (const char* bad : {"false",
                            R"({"type":"object","properties":{"a":false},"required":["a"]})",
                            R"({"type":"object","properties":{"a":{"$ref":"#/$defs/no"}},"required":["a"],"$defs":{"no":false}})",
                            R"({"type":"array","items":false,"minItems":1})",
                            R"({"type":"array","prefixItems":[false]})",
                            R"({"anyOf":[false,false]})",
                            R"({"allOf":[{"type":"integer"},false]})"}) {
        std::string e;
        CHECK(json_schema_to_gbnf(bad, e).empty() && e.find("false") != std::string::npos);
    }
    // as a tool parameter: an optional `false` is dropped, a required one is refused
    auto param = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":false},"required":["a"]}}])",
                                               ToolGrammarOptions{}, err), err);
    CHECK(param && call_ok(param, "<tool_call>\n<function=w>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>") &&
          !pre(param, "<tool_call>\n<function=w>\n<parameter=a>\n1\n</parameter>\n<parameter=b>"));
    CHECK(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"b":false},"required":["b"]}}])", ToolGrammarOptions{}, err).empty() &&
          err.find("false") != std::string::npos);
}

// A $ref's segments are JSON Pointer keys (~1 a slash, ~0 a tilde), and a lone surrogate in a text is U+FFFD.
static void test_pointers_and_surrogates() {
    auto escaped = build(R"({"$ref":"#/$defs/a~1b~0c~01","$defs":{"a/b~c~1":{"type":"integer"}}})");
    CHECK(escaped && ok(escaped, "7") && !ok(escaped, "\"x\""));
    auto lone = build(R"({"const":"a\ud800b"})");
    CHECK(lone && ok(lone, "\"a\xEF\xBF\xBD" "b\""));
    auto pair = build(R"({"const":"\ud83d\ude00"})");
    CHECK(pair && ok(pair, "\"\xF0\x9F\x98\x80\""));
}

// Limits no value meets are refused (an inverted repetition once grew rules without end), and bounds at the ends of the
// range stay in it.
// A schema too deep for the walks over it is refused, whatever nests it; one of any width is not.
static void test_nesting() {
    const auto chain = [](const std::string& before, const std::string& after, int links) {
        std::string defs;
        for (int i = 0; i < links; ++i)
            defs += "\"D" + std::to_string(i) + "\":" + before + R"({"$ref":"#/$defs/D)" + std::to_string(i + 1) + "\"}" + after + ",";
        return R"({"$ref":"#/$defs/D0","$defs":{)" + defs + "\"D" + std::to_string(links) + R"(":{"type":"object"}}})";
    };
    const std::pair<const char*, const char*> links[] = {
        {"", ""},
        {R"({"type":"object","properties":{"n":)", R"(},"required":["n"]})"},
        {R"({"type":"object","properties":{"m":{"type":"null"},"n":)", "}}"},
        {R"({"type":"object","additionalProperties":)", "}"},
        {R"({"type":"array","items":)", "}"},
        {R"({"type":"array","prefixItems":[)", "]}"},
        {R"({"anyOf":[{"type":"null"},)", "]}"},
        {R"({"type":["array","null"],"items":)", "}"},
        {R"({"allOf":[)", R"(,{"type":"object","properties":{"k":{"type":"null"}}}]})"},
        {R"({"allOf":[{"type":"object","properties":{"n":)", R"(}},{"type":"object","properties":{"n":{}}}]})"},
    };
    std::string err;
    for (const auto& [before, after] : links) {
        CHECK(build(chain(before, after, 100)));
        for (const int n : {500, 20000}) {
            err.clear();
            CHECK(json_schema_to_gbnf(chain(before, after, n), err).empty() && err.find("levels deep") != std::string::npos);
        }
    }
    std::string many;
    for (int i = 0; i < 20000; ++i) many += (i ? ",\"p" : "\"p") + std::to_string(i) + R"(":{"type":"null"})";
    auto wide = build(R"({"type":"object","properties":{)" + many + "}}");
    CHECK(wide && ok(wide, R"({"p0":null,"p3":null,"p19999":null})") && !pre(wide, R"({"p3":null,"p0")"));
    // the keys that are not the named one: a group in a group for each character
    const auto named = [](size_t n) { return R"({"type":"object","properties":{")" + std::string(n, 'a') + R"(":{"type":"null"}},"additionalProperties":{"type":"null"}})"; };
    CHECK(build(named(300)));
    CHECK(json_schema_to_gbnf(named(100000), err).empty() && err.find("a property name of 100000 characters") != std::string::npos);
}

static void test_limits() {
    std::string err;
    for (const char* bad : {R"({"type":"array","items":{"type":"integer"},"minItems":5,"maxItems":2})",
                            R"({"type":"string","minLength":5,"maxLength":2})",
                            R"({"type":"string","pattern":"^a{5,2}$"})",
                            R"({"type":"integer","minimum":5,"maximum":2})",
                            R"({"type":"integer","minimum":100,"maximum":5})",
                            R"({"type":"array","items":{"type":"integer"},"minItems":-4294967295})",
                            R"({"type":"array","items":{"type":"integer"},"minItems":4294967297})"}) {
        const std::string gbnf = json_schema_to_gbnf(bad, err);
        CHECK(gbnf.empty() || !Grammar::parse(gbnf, err));
    }
    auto negative = build(R"({"type":"string","pattern":"^a{-1,2}$"})");   // not a repetition: any string
    CHECK(negative && ok(negative, "\"xyz\""));
    auto wide = build(R"({"type":"array","items":{"type":"integer"},"maxItems":4294967297})");
    CHECK(wide && ok(wide, "[]") && ok(wide, "[1,2,3]"));
    auto low = build(R"({"type":"integer","maximum":-9223372036854775808})");
    CHECK(low && !pre(low, "0"));
    auto high = build(R"({"type":"integer","minimum":2000000000000000000})");
    CHECK(high && ok(high, "2000000000000000000") && ok(high, "9000000000000000000") && !ok(high, "1999999999999999999"));
    // one-sided bounds with zeros and ones inside: every number around them, on both sides of zero
    for (const int64_t bound : {10, 11, 100, 101, 105, 110, 211, 990, 1000, 1005, 2011}) {
        auto from = build("{\"type\":\"integer\",\"minimum\":" + std::to_string(bound) + "}");
        auto to = build("{\"type\":\"integer\",\"maximum\":-" + std::to_string(bound) + "}");
        CHECK(from && to);
        int wrong = 0;
        for (int64_t v = 1; from && to && v <= 12000; ++v) {
            wrong += ok(from, std::to_string(v)) != (v >= bound);
            wrong += ok(to, "-" + std::to_string(v)) != (v >= bound);
        }
        CHECK(wrong == 0);
    }
    for (const char* open : {R"({"type":"integer","exclusiveMinimum":-1e30,"exclusiveMaximum":1e30})",
                             R"({"type":"integer","exclusiveMaximum":9223372036854775807})"}) {
        auto g = build(open);
        CHECK(g && ok(g, "-7") && ok(g, "7"));
    }
    // bounds at the ends of the 64-bit integers and past them hold to the last digit; an open side ends at 16 digits
    const char* const ends[] = {"-9223372036854775809", "-9223372036854775808", "-9223372036854775807", "-1", "0",
                                "9223372036854775806", "9223372036854775807", "9223372036854775808", "18446744073709551615"};
    const int n_ends = (int) std::size(ends);
    for (int lo = -1; lo < n_ends; ++lo)
        for (int hi = lo < 0 ? 0 : lo; hi <= n_ends; ++hi) {   // -1 and n_ends: no such bound
            std::string schema = R"({"type":"integer")";
            if (lo >= 0) schema += std::string(",\"minimum\":") + ends[lo];
            if (hi < n_ends) schema += std::string(",\"maximum\":") + ends[hi];
            auto g = build(schema + "}");
            int wrong = !g;
            const bool open = lo < 0 || hi == n_ends;
            for (int v = 0; g && v < n_ends; ++v) {
                const bool in = v >= lo && v <= hi;
                wrong += ok(g, ends[v]) != in && !(in && open);
            }
            if (wrong) std::printf("%s}: %d of the ends wrong\n", schema.c_str(), wrong);
            CHECK(wrong == 0);
        }
    // an inclusive and an exclusive bound together: the tighter one holds, whichever it is
    auto inner = build(R"({"type":"integer","minimum":0,"exclusiveMinimum":5,"maximum":20,"exclusiveMaximum":10})");
    CHECK(inner && !ok(inner, "5") && ok(inner, "6") && ok(inner, "9") && !ok(inner, "10"));
    auto outer = build(R"({"type":"integer","minimum":6,"exclusiveMinimum":0,"maximum":9,"exclusiveMaximum":30})");
    CHECK(outer && !ok(outer, "5") && ok(outer, "6") && ok(outer, "9") && !ok(outer, "10"));
    auto draft4 = build(R"({"type":"integer","minimum":6,"exclusiveMinimum":false})");
    CHECK(draft4 && !ok(draft4, "5") && ok(draft4, "6"));
    auto large = build(R"({"const":1e999})");
    CHECK(large && ok(large, "1e999"));
    auto widest = build(R"({"const":18446744073709551615})");
    CHECK(widest && ok(widest, "18446744073709551615"));
    for (const char* number : {"-", "01", "-01", "1.", ".5", "1.e2", "1e", "1e+", "1-2", "1.2.3", "+1"}) {
        CHECK(json_schema_to_gbnf("{\"const\":" + std::string(number) + "}", err).empty() && err.find("json") != std::string::npos);
    }
    for (const char* number : {"0", "-7", "10", "12345678901234567890"}) {
        auto g = build("{\"const\":" + std::string(number) + "}");
        CHECK(g && ok(g, number));
    }
    auto fraction = build(R"({"enum":[0.5,-0.25,1.5e+3,2E-1]})");
    CHECK(fraction && ok(fraction, "0.5") && ok(fraction, "-0.25") && ok(fraction, "1500.0") && ok(fraction, "0.2"));

    // a $ref's index past any array: the parameter has no schema of its own, and the engine goes on
    const std::string tools = R"([{"name":"w","parameters":{"type":"object","properties":{"a":{"$ref":"#/list/99999999999999999999999"}},"list":[{"type":"integer"}]}}])";
    CHECK(!tool_call_gbnf(tools, ToolGrammarOptions{}, err).empty() || !err.empty());
    CHECK(json_schema_to_gbnf(R"({"$ref":"#/list/99999999999999999999999","list":[{}]})", err).empty() &&
          err.find("out of range") != std::string::npos);
}

// A form with JSON arguments, each call its own block opened by a header that a text block shares.
static void test_json_args() {
    ToolForm f;
    f.call_open = "<|m|>";
    f.fn_mid = "<|j|>{\"name\":{name},\"args\":";
    f.fn_close = "}";
    f.call_close = "<|e|>";
    f.json_args = true;
    f.trigger_pattern = "<\\|m\\|>[^<]";
    const ToolForm saved = tool_form();
    set_tool_form(f);
    std::string err;
    const char* tools = R"([{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}},{"name":"ping"}])";
    auto g = Grammar::parse(tool_call_gbnf(tools, ToolGrammarOptions{}, err), err);
    CHECK(g);
    if (g) {
        const std::string head = "<|m|>get_weather<|j|>{\"name\":\"get_weather\",\"args\":";
        CHECK(call_ok(g, head + "{\"city\":\"Paris\"}}<|e|>"));
        CHECK(call_ok(g, head + "{\"city\":\"Paris\",\"days\":3}}<|e|>"));
        CHECK(!pre(g, head + "{\"days\":3}"));                                  // city is required
        CHECK(!pre(g, head + "{\"city\":3"));                                   // a string
        CHECK(!pre(g, "<|m|>get_weather<|j|>{\"name\":\"ping\""));              // the name repeats the call's
        CHECK(call_ok(g, "<|m|>ping<|j|>{\"name\":\"ping\",\"args\":{}}<|e|>"));
        CHECK(call_ok(g, head + "{\"city\":\"Oslo\"}}<|e|><|m|>ping<|j|>{\"name\":\"ping\",\"args\":{\"x\":[1]}}<|e|>"));
    }
    // the members of a call's objects in any order, nested ones too; a rule's name may look like one of the converter's own
    auto o = Grammar::parse(tool_call_gbnf(R"([{"name":"q","parameters":{"type":"object","properties":{"left":{"type":"integer"},"members-left3":{"type":"integer"},"o":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["b"]}},"required":["left","o"]}}])",
                                           ToolGrammarOptions{}, err), err);
    CHECK(o);
    if (o) {
        const std::string head = "<|m|>q<|j|>{\"name\":\"q\",\"args\":", tail = "}<|e|>";
        CHECK(call_ok(o, head + R"({"o":{"a":1,"b":2},"left":1})" + tail) && call_ok(o, head + R"({"left":1,"members-left3":4,"o":{"b":2}})" + tail));
        CHECK(!pre(o, head + R"({"left":1})") && !pre(o, head + R"({"o":{"a":1})") && !pre(o, head + R"({"left":1,"left")"));
        CHECK(!pre(o, head + R"({"left":1,,)") && !pre(o, head + R"({"left":1,})") && !pre(o, head + "{,"));
    }
    // two tools whose schemas define the same name differently
    auto d = Grammar::parse(tool_call_gbnf(R"([{"name":"a","parameters":{"type":"object","properties":{"v":{"$ref":"#/$defs/T"}},"required":["v"],"$defs":{"T":{"type":"integer"}}}},{"name":"b","parameters":{"type":"object","properties":{"v":{"$ref":"#/$defs/T"}},"required":["v"],"$defs":{"T":{"type":"boolean"}}}}])",
                                           ToolGrammarOptions{}, err), err);
    CHECK(d && call_ok(d, R"(<|m|>a<|j|>{"name":"a","args":{"v":1}}<|e|>)") && call_ok(d, R"(<|m|>b<|j|>{"name":"b","args":{"v":true}}<|e|>)") &&
          !pre(d, R"(<|m|>b<|j|>{"name":"b","args":{"v":1)"));
    auto r = grammar_from_request(R"({"kind":"tools","tool_choice":"auto","tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]})", err);
    CHECK(r.grammar && r.triggers.patterns.size() == 1 && r.triggers.words.empty());
    if (r.grammar) {
        GrammarState s(r.grammar, r.triggers);
        CHECK(s.accept("<|m|>") && s.accept("<|t|>Let me check.<|e|>") && !s.active());   // a text block: no call
        CHECK(s.accept("<|m|>") && s.accept("ping") && s.active());
        CHECK(s.accept("<|j|>{\"name\":\"ping\",\"args\":{\"n\":5}}<|e|>") && s.accepting());
        GrammarState t(r.grammar, r.triggers);
        CHECK(t.accept("<|m|>") && !t.allows("pong<|j|>"));
    }
    set_tool_form(saved);
}

// A call block that starts a call only right after a header's text: the pattern's group is where the grammar starts,
// and the block's words anywhere else are text.
static void test_header_trigger() {
    ToolForm f;
    f.call_open = "<calls>\n";
    f.call_close = "</calls>";
    f.fn_open = "<invoke name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</invoke>\n";
    f.param_open = "<parameter name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</parameter>\n";
    f.text_end = "</parameter>";
    f.trigger_pattern = " to=[^\\s<]+(<calls>)";
    f.trigger_reach = 64;
    const ToolForm saved = tool_form();
    set_tool_form(f);
    std::string err;
    auto r = grammar_from_request(R"({"kind":"tools","tool_choice":"auto","tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]})",
                                  err);
    CHECK(r.grammar && r.triggers.patterns.size() == 1 && r.triggers.reach == 64);
    if (r.grammar) {
        GrammarState s(r.grammar, r.triggers);
        CHECK(s.accept(" to=self") && s.accept("I will write \"<calls>\" and then") && !s.active());   // in a text: no call
        for (int i = 0; i < 100; ++i) CHECK(s.accept(" the name. <calls>") && !s.active());
        CHECK(s.accept(" to=ping") && s.accept("<calls>") && s.active());
        CHECK(!s.allows("x") && !s.allows("\n<invoke name=\"pong"));
        CHECK(s.accept("\n<invoke name=\"ping\">\n<parameter name=\"n\">5</parameter>\n</invoke>\n</calls>") && s.accepting());
    }
    set_tool_form(saved);
}

int main() {
    set_test_tool_form();
    test_json_args();
    test_header_trigger();
    test_request();
    test_scalars();
    test_enum_const();
    test_object();
    test_extra_keys();
    test_reserved_names();
    test_array_nested();
    test_ref();
    test_ref_names();
    test_all_of();
    test_tools();
    test_text_unions();
    test_union_parameters();
    test_definitions_of_several_schemas();
    test_control_escapes();
    test_pattern_escapes();
    test_multibyte_text_end();
    test_calls_end();
    test_calls_share_block();
    test_boolean_schemas();
    test_pointers_and_surrogates();
    test_nesting();
    test_limits();
    if (g_fail) { std::printf("grammar_schema_test: %d failures\n", g_fail); return 1; }
    std::printf("grammar_schema_test: ok\n");
    return 0;
}
