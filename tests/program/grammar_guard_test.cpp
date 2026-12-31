// tests/program/grammar_guard_test.cpp - the pack vocabulary reader and the per-request window check (CPU only).
#include "tool_form_fixture.hpp"
#include "granite/program/grammar/guard.hpp"
#include "granite/program/json_scan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace granite::program::grammar;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// ids: 0 { 1 } 2 "a" 3 : 4 1 5 True 6 <think> 7 </think> 8 <|im_end|> 9 " x" 10 "\n" 11 <tool_call> 12 hello
static const char* kVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"True\": 5, \"<think>\": 6, \"</think>\": 7, "
    "\"<|im_end|>\": 8, \"\xC4\xA0x\": 9, \"\xC4\x8A\": 10, \"<tool_call>\": 11, \"hello\": 12}";
static const char* kTypes = "[1, 1, 1, 1, 1, 1, 4, 4, 3, 1, 1, 4, 1]";
static const char* kTools =
    R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
    R"("properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}],"tool_choice":"auto"})";

static const char* kJsonTools =
    R"({"kind":"json_object","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
    R"("properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}]})";

// 0 <tool_call> 1 </tool_call> 2 "\n<function=f>\n" 3 "</function>\n" 4 hello 5 "<tool" 6 "_call>" 7 <|im_end|>
// 8 "<parameter=flag>\n" 9 true 10 "\n</parameter>\n" 11 "</tool" 12 <t> 13 </t> 14 {: the tags are control tokens
static PackVocab load_call_tokens(const ReplyForm& form) {
    set_reply_form(form);
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack("{\"<tool_call>\": 0, \"</tool_call>\": 1, \"\xC4\x8A<function=f>\xC4\x8A\": 2, \"</function>\xC4\x8A\": 3, \"hello\": 4, "
                          "\"<tool\": 5, \"_call>\": 6, \"<|im_end|>\": 7, \"<parameter=flag>\xC4\x8A\": 8, \"true\": 9, "
                          "\"\xC4\x8A</parameter>\xC4\x8A\": 10, \"</tool\": 11, \"<t>\": 12, \"</t>\": 13, \"{\": 14}",
                          "[3, 3, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 3, 3, 1]", 15, {7}, pv, err));
    set_reply_form(ReplyForm());
    return pv;
}

// a reply of blocks: ids 0 { 1 } 2 "a" 3 : 4 1 5 <|message_model|> 6 <|content_thinking|>
// 7 <|content_text|> 8 <|end_message|> 9 <|content_model_end_sampling|> 10 hello 11 <think>
static const char* kBlockVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"<|message_model|>\": 5, \"<|content_thinking|>\": 6, "
    "\"<|content_text|>\": 7, \"<|end_message|>\": 8, \"<|content_model_end_sampling|>\": 9, \"hello\": 10, \"<think>\": 11}";
static const char* kBlockTypes = "[1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 1, 4]";

static PackVocab load_blocks() {
    ReplyForm f;
    f.header = "<|message_model|>";
    f.think_open = "<|content_thinking|>";
    f.think_close = "<|end_message|>";
    f.answer_open = "<|content_text|>";
    set_reply_form(f);
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kBlockVocab, kBlockTypes, 12, {9}, pv, err));
    set_reply_form(ReplyForm());
    return pv;
}

// the default vocabulary under a form whose model opens its thinking itself
static PackVocab load_opens() {
    ReplyForm f;
    f.opens = true;
    set_reply_form(f);
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kVocab, kTypes, 14, {8}, pv, err));
    set_reply_form(ReplyForm());
    return pv;
}

// a reply of messages: ids 0 { 1 } 2 "a" 3 : 4 1 5 <|start|> 6 <|message|> 7 <|eom|> 8 <|eot|> 9 " to" 10 "=self"
// 11 "=user" 12 "=f" 13 assistant 14 hello 15 "=note" 16 the opening of a call of f, 17 its end
static const char* kMessageVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"<|start|>\": 5, \"<|message|>\": 6, \"<|eom|>\": 7, "
    "\"<|eot|>\": 8, \"\xC4\xA0to\": 9, \"=self\": 10, \"=user\": 11, \"=f\": 12, \"assistant\": 13, \"hello\": 14, \"=note\": 15, "
    "\"<tool_call>\xC4\x8A<function=f>\xC4\x8A\": 16, \"</function>\xC4\x8A</tool_call>\": 17}";
static const char* kMessageTypes = "[1, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1]";

static PackVocab load_messages() {
    ReplyForm f;
    f.header = "<|start|>";
    f.name = "assistant";
    f.think_open = " to=self";
    f.think_close = "<|eom|>";
    f.answer_open = " to=user";
    f.note_open = " to=note";
    f.call_to = " to=";
    f.body = "<|message|>";
    set_reply_form(f);
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kMessageVocab, kMessageTypes, 18, {8}, pv, err));
    set_reply_form(ReplyForm());
    return pv;
}

static PackVocab load() {
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kVocab, kTypes, 14, {8}, pv, err));
    return pv;
}

// the refused row's draws: `tokens` are returned in turn (the last repeats); the masks they were drawn under are kept
struct Draws {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> masks;
    std::vector<float> logits;
    bool fail = false;
    DrawFn draw() {
        return [this](const std::vector<float>& bias, int32_t& t) {
            masks.push_back(bias);
            t = tokens[std::min(masks.size(), tokens.size()) - 1];
            return !fail;
        };
    }
    LogitsFn read() {
        return [this](std::vector<float>& lg) { lg = logits; return true; };
    }
};

int main() {
    set_test_tool_form();
    const PackVocab pv = load();
    CHECK(pv.vocab->bytes(0) == "{");
    CHECK(pv.vocab->bytes(2) == "\"a\"");
    CHECK(pv.vocab->bytes(9) == " x");
    CHECK(pv.vocab->bytes(10) == "\n");
    CHECK(pv.vocab->bytes(8).empty());
    CHECK(pv.vocab->bytes(11) == "<tool_call>");
    CHECK(pv.vocab->bytes(13).empty());
    CHECK(pv.think_open == 6 && pv.think_close == 7);
    {
        PackVocab bad;
        std::string err;
        CHECK(!vocab_from_pack("[1]", kTypes, 14, {}, bad, err));
        CHECK(!vocab_from_pack(kVocab, "{}", 14, {}, bad, err));
        CHECK(!vocab_from_pack(kVocab, "[1, 1, 1, 1", 14, {}, bad, err) && err == "token_type.json: unterminated");
    }
    {   // a pair of surrogates is one character, one alone is none and leaves what follows it
        const auto text = [](const char* json) {
            granite::program::json::Scan s{json};
            std::string out;
            return s.str(out) ? out : "refused";
        };
        CHECK(text(R"("\ud83d\ude00")") == "\xF0\x9F\x98\x80");
        CHECK(text(R"("\ud83d\u0041")") == "\xEF\xBF\xBD" "A");
        CHECK(text(R"("\ud83dx\ude00")") == "\xEF\xBF\xBD" "x" "\xEF\xBF\xBD");
        CHECK(text(R"("\ud83d\u00")") == "refused");
    }

    const std::string jo = R"({"kind":"json_object"})";
    std::string err;
    {   // a valid object passes; a refused row is reported and its mask allows the object's opener only
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err) && g.on());
        const int32_t good[] = {0, 2, 3, 4, 1};
        CHECK(g.scan(good, 5, 0) == -1);
    }
    {
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = 5.0f;
        Draws d{{0}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d.masks.size() == 1 && d.masks[0].size() == pv.vocab->size());
        CHECK(d.masks[0][0] == 5.0f && std::isinf(d.masks[0][12]) && std::isinf(d.masks[0][8]));
        const int32_t rest[] = {2, 3, 4, 1};
        CHECK(g.scan(rest, 4, 0) == -1);
        CHECK(g.misses() == 1 && g.on());
    }
    {   // an end token only where the object is complete
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t early[] = {0, 8};
        CHECK(g.scan(early, 2, 0) == 1);
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t done[] = {0, 1, 8};
        CHECK(h.scan(done, 3, 0) == -1);
    }
    {   // a prompt that ends inside a thinking block: free text until the block closes
        Guard g(pv);
        const int64_t prompt[] = {9, 10, 6, 10};
        CHECK(g.begin(jo, prompt, 4, err));
        const int32_t out[] = {12, 12, 7, 0, 1};
        CHECK(g.scan(out, 5, 0) == -1);
        Guard h(pv);
        const int64_t closed[] = {6, 10, 7, 10};
        CHECK(h.begin(jo, closed, 4, err));
        const int32_t first[] = {12};
        CHECK(h.scan(first, 1, 0) == 0);
    }
    {   // a pack whose thinking tokens are control tokens
        PackVocab cv;
        CHECK(vocab_from_pack(kVocab, "[1, 1, 1, 1, 1, 1, 3, 3, 3, 1, 1, 4, 1]", 14, {8}, cv, err));
        CHECK(cv.think_open == 6 && cv.think_close == 7 && cv.vocab->bytes(6).empty());
        Guard g(cv);
        const int64_t prompt[] = {9, 6, 10};
        CHECK(g.begin(jo, prompt, 3, err));
        const int32_t out[] = {12, 0, 12, 7, 0, 1, 8};
        CHECK(g.scan(out, 7, 0) == -1);
    }
    {   // tools: free text passes, the opener starts the grammar, then the layout is enforced
        Guard g(pv);
        CHECK(g.begin(kTools, nullptr, 0, err) && g.on());
        const int32_t text[] = {12, 9, 12};
        CHECK(g.scan(text, 3, 0) == -1);
        const int32_t call[] = {11, 12};
        CHECK(g.scan(call, 2, 0) == 1);
        Draws d{{10}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn);
        CHECK(d.masks[0][10] == 0.0f && std::isinf(d.masks[0][12]));
    }
    {   // a pack whose call tags are control tokens: the token opens and closes a call, the same characters as text do not
        const PackVocab cv = load_call_tokens({});
        CHECK(cv.tool_tags.size() == 2 && cv.vocab->bytes(0).empty());
        for (const char* order : {R"({"<": 0, "<tool_call>": 1, "tool": 2})", R"({"<tool_call>": 1, "tool": 2, "<": 0})"}) {   // tokens inside a tag
            PackVocab iv;
            CHECK(vocab_from_pack(order, "[3, 3, 3]", 3, {}, iv, err));
            CHECK(iv.tool_tags.size() == 1 && iv.tool_tags[0].second == 1 && iv.call_open == 1);
        }
        Guard g(cv);
        CHECK(g.begin(kTools, nullptr, 0, err));
        const int32_t mention[] = {4, 5, 6, 4, 7};
        CHECK(g.scan(mention, 5, 0) == -1);
        const int32_t as_text[] = {0, 2, 8, 9, 10, 3, 11};
        CHECK(g.scan(as_text, 7, 0) == 6);                // the close is a token too
        Draws d{{1}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 1);
        CHECK(std::count(d.masks[0].begin(), d.masks[0].end(), 0.0f) == 1);
        const int32_t next[] = {0, 2, 8, 9, 10, 3, 1, 7};
        CHECK(g.scan(next, 8, 0) == -1);
        Guard h(cv);
        CHECK(h.begin(kTools, nullptr, 0, err));
        const int32_t no_flag[] = {0, 2, 3};
        CHECK(h.scan(no_flag, 3, 0) == 2);
        Guard k(cv);
        CHECK(k.begin(kTools, nullptr, 0, err));
        const int32_t tag_inside[] = {0, 2, 8, 0};        // a tag is not a value's text
        CHECK(k.scan(tag_inside, 4, 0) == 3);
        // a JSON answer with tools takes a call from the first token
        Guard j(cv);
        CHECK(j.begin(kJsonTools, nullptr, 0, err));
        const int32_t call[] = {0, 2, 8, 9, 10, 3, 1};
        CHECK(j.scan(call, 7, 0) == -1);
        Guard n(cv);
        CHECK(n.begin(kJsonTools, nullptr, 0, err));
        const int32_t text[] = {4};
        CHECK(n.scan(text, 1, 0) == 0);
        Draws d2{{14}, {}, {}};                           // it wrote text: the value, not a call it did not open
        CHECK(n.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 14);
        CHECK(cv.call_open == 0 && std::isinf(d2.masks[0][0]));
        CHECK(j.scan(text, 1, 0) == 0);
        Draws d3{{7}, {}, {}};                            // text after a call: the reply ends
        CHECK(j.redraw({}, d3.draw(), d3.read(), tok) == Redraw::drawn && tok == 7 && std::isinf(d3.masks[0][0]));
        // a forced call: the prompt ends with its opening; a call of an earlier turn is closed
        const int64_t forced[] = {4, 7, 0, 2}, earlier[] = {0, 2, 3, 1, 7, 4}, unknown[] = {4, 7, 0, 4};
        Guard o(cv), e(cv), u(cv);
        CHECK(o.begin(kTools, forced, 4, err) && e.begin(kTools, earlier, 6, err) && u.begin(kTools, unknown, 4, err));
        CHECK(o.scan(text, 1, 0) == 0 && e.scan(text, 1, 0) == -1 && u.scan(text, 1, 0) == -1);
        const int32_t rest[] = {8, 9, 10, 3, 1, 7};
        CHECK(o.scan(rest, 6, 0) == -1);
    }
    {   // a model that opens its thinking itself: what it writes there does not start a call
        ReplyForm f;
        f.think_open = "<t>";
        f.think_close = "</t>";
        f.opens = true;
        const PackVocab cv = load_call_tokens(f);
        Guard g(cv);
        CHECK(g.begin(kTools, nullptr, 0, err));
        const int32_t out[] = {12, 4, 0, 4, 13, 4, 0, 4};
        CHECK(g.scan(out, 8, 0) == 7);
        Guard j(cv);
        CHECK(j.begin(kJsonTools, nullptr, 0, err));
        const int32_t late[] = {12, 4, 13, 0, 12};        // not in a call
        CHECK(j.scan(late, 5, 0) == 4);
    }
    {   // a forced call whose opening tag is an added token: the prompt's text starts the grammar, an earlier turn's does not
        const PackVocab tv = load();
        const int64_t forced[] = {12, 11}, earlier[] = {11, 12, 8, 12};
        const int32_t text[] = {12};
        Guard g(tv), h(tv);
        CHECK(g.begin(kTools, forced, 2, err) && g.scan(text, 1, 0) == 0);
        CHECK(h.begin(kTools, earlier, 4, err) && h.scan(text, 1, 0) == -1);
    }
    {   // a reply of blocks whose calls open with the header every block has: the name after it tells a call
        ToolForm f;
        f.call_open = "<|m|>";
        f.fn_mid = "<|j|>{\"name\":{name},\"args\":";
        f.fn_close = "}";
        f.call_close = "<|e|>";
        f.json_args = true;
        f.trigger_pattern = "<\\|m\\|>[^<]";
        const ToolForm saved = tool_form();
        set_tool_form(f);
        ReplyForm r;
        r.header = "<|m|>";
        r.think_open = "<|think|>";
        r.think_close = "<|e|>";
        r.answer_open = "<|text|>";
        set_reply_form(r);
        // 0 <|m|> 1 <|think|> 2 <|text|> 3 <|e|> 4 <|end|> 5 <|j|> 6 f 7 g 8 {"name":"f","args": 9 {"flag":true} 10 } 11 hello 12 {
        PackVocab bv;
        CHECK(vocab_from_pack("{\"<|m|>\": 0, \"<|think|>\": 1, \"<|text|>\": 2, \"<|e|>\": 3, \"<|end|>\": 4, \"<|j|>\": 5, \"f\": 6, \"g\": 7, "
                              "\"{\\\"name\\\":\\\"f\\\",\\\"args\\\":\": 8, \"{\\\"flag\\\":true}\": 9, \"}\": 10, \"hello\": 11, \"{\": 12}",
                              "[3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1]", 13, {4}, bv, err));
        CHECK(bv.tool_tags.size() == 3);
        Guard g(bv);
        CHECK(g.begin(kTools, nullptr, 0, err));
        const int32_t out[] = {0, 1, 11, 3, 0, 2, 11, 6, 3, 0, 6, 5, 8, 9, 10, 3, 0, 6, 5, 8, 9, 10, 3, 4};
        CHECK(g.scan(out, 24, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(kTools, nullptr, 0, err));
        const int32_t wrong[] = {0, 1, 11, 3, 0, 7};
        CHECK(h.scan(wrong, 6, 0) == 5);
        Draws d{{6}, {}, {}};
        int32_t tok = -1;
        CHECK(h.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 6);
        CHECK(d.masks[0][1] == 0.0f && d.masks[0][2] == 0.0f && std::isinf(d.masks[0][11]) && std::isinf(d.masks[0][4]));
        const int32_t open_call[] = {5, 8, 9, 10, 4};     // the reply does not end before the call's own end
        CHECK(h.scan(open_call, 5, 0) == 4);
        Draws d2{{3}, {}, {}};
        CHECK(h.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 3);
        const int64_t forced[] = {11, 3, 0};
        Guard o(bv);
        CHECK(o.begin(kTools, forced, 3, err));           // any tool: the header alone
        const int32_t text_tag[] = {2};
        CHECK(o.scan(text_tag, 1, 0) == 0);
        const int32_t rest[] = {6, 5, 8, 9, 10, 3, 4};
        CHECK(o.scan(rest, 7, 0) == -1);
        // a JSON answer with tools: a block holds the value or a call
        Guard v(bv), c(bv), w(bv);
        CHECK(v.begin(kJsonTools, nullptr, 0, err) && c.begin(kJsonTools, nullptr, 0, err) && w.begin(kJsonTools, nullptr, 0, err));
        const int32_t value[] = {0, 1, 11, 3, 0, 12, 10, 3, 4};
        CHECK(v.scan(value, 9, 0) == -1);
        const int32_t call[] = {0, 1, 11, 3, 0, 6, 5, 8, 9, 10, 3, 4};
        CHECK(c.scan(call, 12, 0) == -1);
        const int32_t tagged[] = {0, 11};
        CHECK(w.scan(tagged, 2, 0) == 1);
        Draws d3{{6}, {}, {}};
        CHECK(w.redraw({}, d3.draw(), d3.read(), tok) == Redraw::drawn && tok == 6);
        CHECK(d3.masks[0][12] == 0.0f && d3.masks[0][2] == 0.0f && std::isinf(d3.masks[0][7]));
        set_reply_form(ReplyForm());
        set_tool_form(saved);
    }
    {   // a reply of blocks: thinking blocks pass, the grammar holds the answer block, the ends wait for the value
        const PackVocab bv = load_blocks();
        CHECK(bv.block_header == 5 && bv.think_open == 6 && bv.answer_open == 7 && bv.think_close == 8);
        CHECK(bv.vocab->end_ids().size() == 2);   // the turn's end and the block's end
        const int64_t prompt[] = {10, 8};          // the user's turn closed
        Guard g(bv);
        CHECK(g.begin(jo, prompt, 2, err));
        const int32_t think[] = {5, 6, 10, 10, 8, 5, 6, 10, 8, 5, 7, 0, 2, 3};
        CHECK(g.scan(think, 14, 0) == -1);
        // mid-object: the turn's end and the block's end are refused, and the redraw's mask has neither
        const int32_t stop[] = {9};
        CHECK(g.scan(stop, 1, 0) == 0);
        Draws d{{4}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 4);
        CHECK(std::isinf(d.masks[0][9]) && std::isinf(d.masks[0][8]) && std::isinf(d.masks[0][5]) && d.masks[0][4] == 0.0f);
        const int32_t end_early[] = {8};
        CHECK(g.scan(end_early, 1, 0) == 0);
        Draws d2{{1}, {}, {}};
        CHECK(g.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 1);
        // complete: the block's end, then only the turn's end
        const int32_t close[] = {8, 9};
        CHECK(g.scan(close, 2, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(jo, prompt, 2, err));
        const int32_t more[] = {5, 7, 0, 1, 8, 5};
        CHECK(h.scan(more, 6, 0) == 5);
    }
    {   // a reply of blocks: the answer right after the header (no text tag); the turn's end inside thinking is refused
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bare[] = {5, 0, 1, 8, 9};
        CHECK(g.scan(bare, 5, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t cut[] = {5, 6, 10, 9};
        CHECK(h.scan(cut, 4, 0) == 3);
        Draws d{{10}, {}, {}};
        int32_t tok = -1;
        CHECK(h.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn);
        CHECK(std::isinf(d.masks[0][9]) && d.masks[0][8] == 0.0f && d.masks[0][10] == 0.0f);
        // before a header only a header; after it, a tag or the value's first text
        Guard k(bv);
        CHECK(k.begin(jo, nullptr, 0, err));
        const int32_t text[] = {10};
        CHECK(k.scan(text, 1, 0) == 0);
        Draws d3{{5}, {}, {}};
        CHECK(k.redraw({}, d3.draw(), d3.read(), tok) == Redraw::drawn && tok == 5);
        CHECK(d3.masks[0][5] == 0.0f && std::isinf(d3.masks[0][0]) && std::isinf(d3.masks[0][6]));
        const int32_t text2[] = {10};
        CHECK(k.scan(text2, 1, 0) == 0);
        Draws d4{{6}, {}, {}};
        CHECK(k.redraw({}, d4.draw(), d4.read(), tok) == Redraw::drawn && tok == 6);
        CHECK(d4.masks[0][0] == 0.0f && d4.masks[0][6] == 0.0f && d4.masks[0][7] == 0.0f && std::isinf(d4.masks[0][10]));
    }
    {   // "think": false: no thinking block; the header takes the answer
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"json_object","think":false})", nullptr, 0, err));
        const int32_t think[] = {5, 6};
        CHECK(g.scan(think, 2, 0) == 1);
        const int32_t answer[] = {7, 0, 1, 8, 9};
        CHECK(g.scan(answer, 5, 0) == -1);
    }
    {   // a model that opens its thinking: one block may come first, and its tokens are no text of the answer
        const PackVocab ov = load_opens();
        Guard g(ov);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t think[] = {6, 12, 12, 7, 0};
        CHECK(g.scan(think, 5, 0) == -1);
        const int32_t inside[] = {6};
        CHECK(g.scan(inside, 1, 0) == 0);
        Draws d{{2}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 2);
        CHECK(std::isinf(d.masks[0][6]) && std::isinf(d.masks[0][7]));
        const int32_t rest[] = {3, 4, 1, 8};
        CHECK(g.scan(rest, 4, 0) == -1);
        // the answer at once, and what the first mask has
        Guard h(ov);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t text[] = {12};
        CHECK(h.scan(text, 1, 0) == 0);
        Draws d2{{0}, {}, {}};
        CHECK(h.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d2.masks[0][6] == 0.0f && std::isinf(d2.masks[0][7]) && std::isinf(d2.masks[0][12]));
        // thinking off, and a thinking the server closed at the prompt's end: the answer only
        const int32_t open[] = {6};
        Guard off(ov);
        CHECK(off.begin(R"({"kind":"json_object","think":false})", nullptr, 0, err));
        CHECK(off.scan(open, 1, 0) == 0);
        Guard closed(ov);
        const int64_t prompt[] = {12, 6, 12, 7};
        CHECK(closed.begin(jo, prompt, 4, err));
        CHECK(closed.scan(open, 1, 0) == 0);
        // tools: thinking passes as before, a think token inside a call does not
        Guard t(ov);
        CHECK(t.begin(kTools, nullptr, 0, err));
        const int32_t free_text[] = {6, 12, 7, 12, 11};
        CHECK(t.scan(free_text, 5, 0) == -1);
        CHECK(t.scan(open, 1, 0) == 0);
        // without `opens` a think token at the answer's start is refused
        Guard plain(pv);
        CHECK(plain.begin(jo, nullptr, 0, err));
        CHECK(plain.scan(open, 1, 0) == 0);
    }
    {   // a reply of messages: the thinking to self passes, the grammar holds the message to the user
        const PackVocab mv = load_messages();
        CHECK(mv.message == 5 && mv.body == 6 && mv.think_close == 7 && mv.block_header == -1 && mv.think_open == -1);
        const int64_t prompt[] = {5, 14, 6, 14, 8, 5, 13};   // a user's message, then the reply's opening
        const auto start = [&](const std::string& what) {
            Guard g(mv);
            CHECK(g.begin(what, prompt, 7, err) && g.on());
            return g;
        };
        const int32_t reply[] = {9, 10, 6, 14, 14, 7, 5, 13, 9, 11, 6, 0, 2, 3, 4, 1, 8};
        Guard g = start(jo);
        CHECK(g.scan(reply, 17, 0) == -1);
        Guard no_end = start(jo);          // the next message opened without the end of the thinking
        const int32_t skipped[] = {9, 10, 6, 14, 5, 13, 9, 11, 6, 0, 1, 8};
        CHECK(no_end.scan(skipped, 12, 0) == -1);
        Guard early = start(jo);           // the object is open: neither the turn's nor the message's end
        const int32_t cut[] = {9, 11, 6, 0, 8};
        CHECK(early.scan(cut, 5, 0) == 4);
        const int32_t eom[] = {7};
        CHECK(early.scan(eom, 1, 0) == 0);
        // the value without a recipient is refused, and the mask holds the recipients' first text
        Guard bare = start(jo);
        const int32_t value[] = {0};
        CHECK(bare.scan(value, 1, 0) == 0);
        Draws d{{9}, {}, {}};
        int32_t tok = -1;
        CHECK(bare.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 9);
        CHECK(std::isinf(d.masks[0][0]) && std::isinf(d.masks[0][10]) && std::isinf(d.masks[0][6]) && std::isinf(d.masks[0][8]));
        const int32_t tool[] = {12};
        CHECK(bare.scan(tool, 1, 0) == 0);     // no tool in this request
        Draws d2{{11}, {}, {}};
        CHECK(bare.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 11);
        CHECK(d2.masks[0][10] == 0.0f && std::isinf(d2.masks[0][12]) && std::isinf(d2.masks[0][6]));
        const int32_t more[] = {14};
        CHECK(bare.scan(more, 1, 0) == 0);     // the recipient is complete: only its message
        Draws d3{{6}, {}, {}};
        CHECK(bare.redraw({}, d3.draw(), d3.read(), tok) == Redraw::drawn && tok == 6);
        CHECK(std::isinf(d3.masks[0][14]));
        // between two messages only an opener
        Guard mid = start(jo);
        const int32_t after[] = {9, 10, 6, 7, 9};
        CHECK(mid.scan(after, 5, 0) == 4);
        Draws d4{{5}, {}, {}};
        CHECK(mid.redraw({}, d4.draw(), d4.read(), tok) == Redraw::drawn && tok == 5);
        CHECK(std::isinf(d4.masks[0][9]));
        // thinking off: the answer's recipient only
        Guard off = start(R"({"kind":"json_object","think":false})");
        CHECK(off.scan(reply, 2, 0) == 1);
        // a JSON answer with tools: a note or a call rules out the value, even across a thinking message
        ReplyForm form = mv.form;
        set_reply_form(form);
        const std::string tools = R"({"kind":"json_object","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}]})";
        Guard value_only = start(tools), noted = start(tools), called = start(tools), thought = start(tools);
        set_reply_form(ReplyForm());
        CHECK(thought.scan(reply, 17, 0) == -1);          // no note or call before the thinking: the value still passes
        const int32_t to_user[] = {9, 11, 6, 16};
        CHECK(value_only.scan(to_user, 4, 0) == 3);
        const int32_t object[] = {0, 1, 7};
        CHECK(value_only.scan(object, 3, 0) == 2);        // no message after the answer
        const int32_t note[] = {9, 15, 6, 14, 14, 8};
        CHECK(noted.scan(note, 6, 0) == 5);               // the turn does not end in a note
        Draws d5{{7}, {}, {}};
        CHECK(noted.redraw({}, d5.draw(), d5.read(), tok) == Redraw::drawn && tok == 7);
        CHECK(std::isinf(d5.masks[0][8]) && d5.masks[0][14] == 0.0f);
        const int32_t to_user_after[] = {5, 13, 9, 11};
        CHECK(noted.scan(to_user_after, 4, 0) == 3);
        const int32_t think[] = {10, 6, 14, 7};          // the same header to self, then the server's close
        CHECK(noted.scan(think, 4, 0) == -1);
        CHECK(noted.scan(to_user_after, 4, 0) == 3);
        Draws d6{{12}, {}, {}};
        CHECK(noted.redraw({}, d6.draw(), d6.read(), tok) == Redraw::drawn && tok == 12);
        CHECK(std::isinf(d6.masks[0][11]));
        const int32_t calls[] = {6, 16, 17, 7, 5, 13, 9, 12, 6, 16, 17, 8};
        CHECK(noted.scan(calls, 12, 0) == -1);
        const int32_t not_a_call[] = {9, 12, 6, 0};
        CHECK(called.scan(not_a_call, 4, 0) == 3);
        const int32_t note_without_tools[] = {9, 15};
        Guard alone = start(jo);
        CHECK(alone.scan(note_without_tools, 2, 0) == 1);
        // a pass that goes on inside the answer, its first tokens in the prompt
        Guard inside(mv);
        const int64_t open[] = {5, 13, 9, 11, 6};
        CHECK(inside.begin(jo, open, 5, err));
        const int32_t rest[] = {0, 1, 8};
        CHECK(inside.scan(rest, 3, 0) == -1);
        // tool calls stay lazy: free text of any recipient passes
        Guard lazy = start(kTools);
        CHECK(lazy.scan(reply, 11, 0) == -1);
    }
    {   // tool_choice none: no grammar, the guard stays off
        Guard g(pv);
        CHECK(g.begin(R"({"kind":"tools","tools":[{"name":"f","parameters":{}}],"tool_choice":"none"})", nullptr, 0, err));
        CHECK(!g.on());
    }
    {   // a slot's guard is its own: two interleaved windows, one refused row each, the states stay apart
        Guard a(pv), b(pv);
        CHECK(a.begin(jo, nullptr, 0, err) && b.begin(jo, nullptr, 0, err));
        const int32_t wa[] = {0, 2, 12, 4};   // refused at row 2
        const int32_t wb[] = {0, 2, 3, 4};
        CHECK(a.scan(wa, 4, 0) == 2);
        CHECK(b.scan(wb, 4, 0) == -1);
        Draws d{{3}, {}, {}};
        int32_t tok = -1;
        CHECK(a.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 3);
        CHECK(d.masks[0][3] == 0.0f && std::isinf(d.masks[0][12]));
        const int32_t na[] = {4, 1};
        CHECK(a.scan(na, 2, 0) == -1);   // the corrected row 3 is what the slot continues from
        const int32_t nb[] = {1};
        CHECK(b.scan(nb, 1, 0) == -1);
        CHECK(a.misses() == 1 && b.misses() == 0);
    }
    {   // a draw refused once is drawn again under a freshly built mask; the guard stays on
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12, 0}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d.masks.size() == 2 && d.masks[0] == d.masks[1] && g.on() && g.fallbacks() == 0);
        const int32_t rest[] = {1, 8};
        CHECK(g.scan(rest, 2, 0) == -1);   // the object is complete: enforcement went on
    }
    {   // refused twice: the highest logit among the tokens the grammar accepts, never a refused one
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        d.logits[12] = 9.0f;   // refused, and the likeliest of all
        d.logits[2] = 4.0f;    // `"a"` opens no object either
        d.logits[0] = 1.0f;    // `{`: the only token the grammar accepts
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::fallback && tok == 0);
        CHECK(d.masks.size() == 2 && g.fallbacks() == 1 && g.on());
        const int32_t rest[] = {1, 8};
        CHECK(g.scan(rest, 2, 0) == -1);
    }
    {   // the fallback adds the request's own bias to the logits
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        int32_t tok = -1;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::fallback && tok == 0);
    }
    {   // no token allowed: the request's bias rules out every one the grammar allows
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = -INFINITY;   // `{` is the only token the grammar allows
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        int32_t tok = -7;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::dead && tok == -7);
        CHECK(d.masks.empty() && !g.on());
    }
    {   // a failed draw or logits read is a failure, not a verdict on the grammar
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12}, {}, {}};
        d.fail = true;
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::failed && g.on());
        Draws e{{12}, {}, {}};
        CHECK(g.redraw({}, e.draw(), [](std::vector<float>&) { return false; }, tok) == Redraw::failed);
    }
    {   // a first window's rows before the generated ones are prompt tokens: not fed to the grammar
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t rows[] = {12, 9, 0, 1};   // two prompt tokens the object grammar would refuse, then {}
        CHECK(g.scan(rows, 4, 2) == -1);
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        CHECK(h.scan(rows, 4, 0) == 0);          // fed from row 0 they are refused
        Guard k(pv);
        CHECK(k.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12, 9, 12};
        CHECK(k.scan(bad, 3, 2) == 2);           // the first generated row is the one reported
    }
    {   // the last think tag decides, however far back it is
        Guard g(pv);
        std::vector<int64_t> prompt = {6};
        for (int i = 0; i < 40; ++i) prompt.push_back(12);
        CHECK(g.begin(jo, prompt.data(), prompt.size(), err));
        const int32_t free_text[] = {12, 12, 7, 0, 1};
        CHECK(g.scan(free_text, 5, 0) == -1);   // still inside the block: free text until it closes
        Guard h(pv);
        std::vector<int64_t> closed = {6, 7};
        for (int i = 0; i < 40; ++i) closed.push_back(12);
        CHECK(h.begin(jo, closed.data(), closed.size(), err));
        const int32_t first[] = {12};
        CHECK(h.scan(first, 1, 0) == 0);        // the block closed long ago: enforced from the first token
    }
    {
        Guard g(pv);
        CHECK(!g.begin("{", nullptr, 0, err));
    }
    if (g_fail == 0) std::printf("grammar_guard_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
