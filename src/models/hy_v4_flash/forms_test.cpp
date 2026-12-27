// src/models/hy_v4_flash/forms_test.cpp - the grammar of tool calls and JSON answers over the model's own tags, which are added tokens
// with text: thinking is free, calls lie side by side in one block, a call the prompt opens is held to its schema.
#include "granite/model/adapter.hpp"
#include "granite/program/grammar/guard.hpp"

#include <cstdio>
#include <memory>

namespace granite::models::hy_v4_flash {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace gr = granite::program::grammar;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) ++failures, std::printf("FAIL %s\n", what);
}

// the token that breaks the reply, or -1
int breaks(const gr::PackVocab& v, const char* request, const std::vector<int64_t>& prompt, const std::vector<int32_t>& reply) {
    gr::Guard g(v);
    std::string err;
    if (!g.begin(request, prompt.data(), prompt.size(), err)) return std::printf("%s\n", err.c_str()), -2;
    return g.scan(reply.data(), (int) reply.size(), 0);
}

}  // namespace

int main() {
    const std::unique_ptr<granite::model::ModelAdapter> a = granite::models::hy_v4_flash::make_adapter();
    gr::set_tool_form(a->tool_form());
    gr::set_reply_form(a->reply_form());
    enum { Think, EndThink, Calls, EndCalls, Call, EndCall, Key, EndKey, Value, EndValue, End, F, G, City, Oslo, Days, Two, Open, Close, Hello, Line };
    gr::PackVocab v;
    std::string err;
    check(gr::vocab_from_pack("{\"<think>\": 0, \"</think>\": 1, \"<tool_calls>\": 2, \"</tool_calls>\": 3, \"<tool_call>\": 4, \"</tool_call>\": 5, \"<arg_key>\": 6, "
                          "\"</arg_key>\": 7, \"<arg_value>\": 8, \"</arg_value>\": 9, \"<end>\": 10, \"f\": 11, \"g\": 12, \"city\": 13, \"Oslo\": 14, \"days\": 15, "
                          "\"2\": 16, \"{\": 17, \"}\": 18, \"hello\": 19, \"\xC4\x8A\": 20}",
                          "[4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]", 21, {End}, v, err), "the vocabulary is read");
    check(v.think_open == Think && v.think_close == EndThink && v.call_open == Calls, "the tags are found");

    const char* tools = R"({"kind":"tools","tool_choice":"auto","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
                        R"("properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},{"type":"function","function":{"name":"g"}}]})";
    const std::vector<int64_t> thinks{Think}, answers{Think, EndThink};
    const std::vector<int32_t> call{Call, F, Key, City, EndKey, Value, Oslo, EndValue, Key, Days, EndKey, Value, Two, EndValue, EndCall};
    std::vector<int32_t> reply{Calls, Hello, EndThink, Hello, Calls};   // the block's tag in the thinking is no call
    reply.insert(reply.end(), call.begin(), call.end());
    reply.insert(reply.end(), {Call, G, EndCall, EndCalls, End});
    check(breaks(v, tools, thinks, reply) == -1, "a thought, a text and two calls side by side");
    check(breaks(v, tools, answers, {Hello, Calls, Hello}) == 2, "a block holds calls");
    check(breaks(v, tools, answers, {Calls, Call, F, EndCall}) == 3, "a required argument");
    check(breaks(v, tools, answers, {Calls, Call, F, Key, City, EndKey, Value, Oslo, EndValue, Key, Days, EndKey, Value, Hello}) == 13, "an integer");
    check(breaks(v, tools, answers, {Calls, Call, G, EndCall, Line}) == 4, "nothing between two calls");
    check(breaks(v, tools, answers, {Calls, Call, G, EndCall, End}) == 4, "the reply does not end inside the block");
    check(breaks(v, tools, {Think, EndThink, Calls, Call, F}, {EndCall}) == 0, "a call the prompt opened is held to its schema");
    check(breaks(v, tools, {Think, EndThink, Calls, Call, F}, {Key, City, EndKey, Value, Hello, EndValue, EndCall, EndCalls, End}) == -1, "and goes on");
    check(breaks(v, tools, {Calls, Call, G, EndCall, EndCalls, End, Hello, Think, EndThink}, {Hello, End}) == -1, "a call of an earlier turn opens none");

    const char* json = R"({"kind":"json_object"})";
    check(breaks(v, json, thinks, {Hello, EndThink, Open, Close, End}) == -1, "a thought, then the value");
    check(breaks(v, json, thinks, {Hello, EndThink, Hello}) == 2, "the answer is the value");
    check(breaks(v, json, answers, {Hello}) == 0, "with no thinking the value comes first");
    return failures ? 1 : 0;
}
