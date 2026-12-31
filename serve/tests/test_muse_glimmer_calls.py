"""Muse Glimmer replies through the server against a scripted engine (no GPU, no pack): the `self` message in
`reasoning_content`, the `commentary` and `user` messages in `content`, one or several call messages as `tool_calls`
whole and streamed, the tool results of a follow-up turn in the prompt, tool_choice with and without thinking, a turn
that ends inside its reasoning, and the effort mapping."""
import json
import unittest
import urllib.error
import urllib.request

from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.engine.process import REPLY_AT_KEY
from serve.handler import serve
from serve.models.muse_glimmer import CALLS_END, EOM, EOT, INVOKE_END, MESSAGE, OPENER, PARAM, PARAM_END, START, MuseGlimmer
from serve.tests.test_mistral5_calls import ContinuingEngine
from serve.tests.test_muse_glimmer_dialect import COMMENTARY, NEXT, SELF, USER, call, service

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {
              "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "time", "description": "clock", "parameters": {"type": "object", "properties": {}}}}]
NAMED = {"type": "function", "function": {"name": "get_weather"}}
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
THOUGHT = "The user wants the weather."
ONE = SELF + THOUGHT + NEXT + COMMENTARY + "Checking." + NEXT + call("get_weather", city="Paris", days=2)
TWO = ONE + NEXT + call("time")
ANSWER = SELF + "Easy." + NEXT + USER + "It is 4."
PARIS = ("get_weather", {"city": "Paris", "days": 2})
ROME = f'{PARAM} name="city">Rome{PARAM_END}\n{INVOKE_END}\n{CALLS_END}'      # a call's block after its opening


class Base(unittest.TestCase):
    MSG = [{"role": "user", "content": "weather in Paris and the time?"}]

    def serve(self, *scripts):
        """One script an engine pass; each ends with the end of the turn."""
        self.svc = service(*scripts)
        self.engine, self.tok = self.svc.engine, self.svc.tok
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, body, stream=False, path="/v1/chat/completions"):
        req = urllib.request.Request(self.base + path, data=json.dumps({"model": "muse", "max_tokens": 4000, **body}).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode()
        return raw if stream else json.loads(raw)

    def prompts(self):
        return [self.tok.decode(ids) for ids, _ in self.engine.requests]

    def whole(self, body):
        """-> (reasoning, content, [(name, arguments)], finish)"""
        c = self.post(body)["choices"][0]
        m = c["message"]
        calls = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in m.get("tool_calls") or []]
        return m.get("reasoning_content") or "", m.get("content") or "", calls, c["finish_reason"]

    def streamed(self, body):
        reasoning = content = ""
        names, args, finish = {}, {}, None
        for line in self.post({**body, "stream": True}, stream=True).splitlines():
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])["choices"][0]
            d = c["delta"]
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                names.setdefault(tc["index"], tc["function"].get("name"))
                args[tc["index"]] = args.get(tc["index"], "") + (tc["function"].get("arguments") or "")
            finish = c["finish_reason"] or finish
        return reasoning, content, [(names[i], json.loads(args[i])) for i in sorted(names)], finish

    def both(self, body, *scripts):
        """The reply whole and streamed, each from a server of its own."""
        for read in (self.whole, self.streamed):
            self.serve(*scripts)
            yield read(body)


class Replies(Base):
    def test_reasoning_and_answer_split(self):
        for got in self.both({"messages": self.MSG}, ANSWER):
            self.assertEqual(got, ("Easy.", "It is 4.", [], "stop"))

    def test_commentary_and_one_call(self):
        for got in self.both({"messages": self.MSG, "tools": TOOLS}, ONE):
            self.assertEqual(got, (THOUGHT, "Checking.", [PARIS], "tool_calls"))

    def test_several_calls(self):
        for got in self.both({"messages": self.MSG, "tools": TOOLS}, TWO):
            self.assertEqual(got, (THOUGHT, "Checking.", [PARIS, ("time", {})], "tool_calls"))
        self.serve(TWO)
        calls = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len({c["id"] for c in calls}), 2)

    def test_a_call_on_the_messages_route(self):
        tools = [{"name": t["function"]["name"], "input_schema": t["function"]["parameters"]} for t in TOOLS]
        self.serve(ONE)
        blocks = self.post({"messages": self.MSG, "tools": tools}, path="/v1/messages")["content"]
        self.assertEqual([(b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"], [PARIS])
        self.assertEqual([b["text"] for b in blocks if b["type"] == "text"], ["Checking."])
        self.serve(ONE)
        partial = ""
        for line in self.post({"messages": self.MSG, "tools": tools, "stream": True}, stream=True, path="/v1/messages").splitlines():
            if line.startswith("data: {") and json.loads(line[6:]).get("delta", {}).get("type") == "input_json_delta":
                partial += json.loads(line[6:])["delta"]["partial_json"]
        self.assertEqual(json.loads(partial), PARIS[1])

    def test_tool_results_in_a_follow_up_turn(self):
        self.serve(ONE, SELF + "Done." + NEXT + USER + "Sunny in Paris.")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": first["content"], "reasoning_content": first["reasoning_content"],
                            "tool_calls": first["tool_calls"]},
                           {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"], "content": "Sunny, 21C"}]
        self.assertEqual(self.post({"messages": msgs, "tools": TOOLS})["choices"][0]["message"]["content"], "Sunny in Paris.")
        self.assertTrue(self.prompts()[-1].endswith(
            f"{OPENER}{ONE}{EOT}{START}tool get_weather{MESSAGE}<tool_output name=\"get_weather\">\nSunny, 21C\n</tool_output>{EOT}{OPENER}"))

    def test_several_results_in_one_turn(self):
        self.serve(TWO, USER + "ok")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": None, "tool_calls": first["tool_calls"]}] + [
            {"role": "tool", "tool_call_id": c["id"], "content": r} for c, r in zip(first["tool_calls"], ("Sunny", "noon"))]
        self.post({"messages": msgs, "tools": TOOLS})
        result = lambda name, text: f"{START}tool {name}{MESSAGE}<tool_output name=\"{name}\">\n{text}\n</tool_output>{EOT}"
        self.assertTrue(self.prompts()[-1].endswith(
            OPENER + call("get_weather", city="Paris", days=2) + NEXT + call("time") + EOT
            + result("get_weather", "Sunny") + result("time", "noon") + OPENER))


class ToolChoice(Base):
    OPENING = MuseGlimmer().forced_opening("get_weather")
    # the choice, the opening the server writes, and how the model goes on after it
    CHOICES = (("required", MuseGlimmer().forced_opening(None), 'get_weather">\n' + ROME), (NAMED, OPENING, ROME))
    CALL = [("get_weather", {"city": "Rome"})]

    def test_without_thinking_the_opening_ends_the_prompt(self):
        for choice, opening, rest in self.CHOICES:
            body = {"messages": self.MSG, "tools": TOOLS, "tool_choice": choice, **NO_THINKING}
            for got in self.both(body, rest):
                with self.subTest(choice=choice):
                    self.assertEqual(got, ("", "", self.CALL, "tool_calls"))
                    (prompt,) = self.prompts()
                    self.assertTrue(prompt.endswith(EOT + OPENER + opening), prompt[-120:])

    def test_the_only_tool_is_named(self):
        self.serve(ROME)
        self.assertEqual(self.whole({"messages": self.MSG, "tools": TOOLS[:1], "tool_choice": "required", **NO_THINKING})[2:],
                         (self.CALL, "tool_calls"))
        self.assertTrue(self.prompts()[0].endswith(OPENER + self.OPENING))

    def test_with_thinking_the_opening_follows_the_reasoning(self):
        for choice, opening, rest in self.CHOICES:
            body = {"messages": self.MSG, "tools": TOOLS, "tool_choice": choice}
            for got in self.both(body, SELF + THOUGHT + NEXT, rest):
                with self.subTest(choice=choice):
                    self.assertEqual(got, (THOUGHT, "", self.CALL, "tool_calls"))
                    first, second = self.prompts()
                    self.assertEqual(second, first + SELF + THOUGHT + NEXT + opening)

    def test_a_turn_that_ends_in_its_reasoning_gets_the_opening(self):
        body = {"messages": self.MSG, "tools": TOOLS, "tool_choice": NAMED}
        for got in self.both(body, SELF + THOUGHT, ROME):
            self.assertEqual(got, (THOUGHT, "", self.CALL, "tool_calls"))
            first, second = self.prompts()
            self.assertEqual(second, first + SELF + THOUGHT + EOM + OPENER + self.OPENING)
            self.assertNotIn(REPLY_AT_KEY, self.engine.requests[-1][1])

    def test_a_reply_that_opens_with_a_call_of_its_own_is_left_alone(self):
        for got in self.both({"messages": self.MSG, "tools": TOOLS, "tool_choice": "required"}, call("time")):
            self.assertEqual(got, ("", "", [("time", {})], "tool_calls"))
            self.assertEqual(len(self.prompts()), 1)

    def test_the_opening_follows_a_commentary_too(self):
        body = {"messages": self.MSG, "tools": TOOLS, "tool_choice": NAMED}
        for got in self.both(body, COMMENTARY + "Checking." + NEXT, ROME):
            self.assertEqual(got, ("", "Checking.", self.CALL, "tool_calls"))
            first, second = self.prompts()
            self.assertEqual(second, first + COMMENTARY + "Checking." + NEXT + self.OPENING)

    def test_none_offers_no_tools(self):
        for choice, offered in (("none", False), ("auto", True)):
            self.serve(ANSWER)
            self.post({"messages": self.MSG, "tools": TOOLS, "tool_choice": choice})
            self.assertEqual('{"name": "get_weather"' in self.prompts()[0], offered, choice)

    def test_none_keeps_call_bodies_as_text(self):
        other = call("unlisted")
        self.serve(ONE + NEXT + other + NEXT + USER + "Done.")
        text = "\n\n".join(("Checking.", ONE.rsplit(MESSAGE, 1)[1], other.split(MESSAGE)[1], "Done."))
        for extra in ({"tools": TOOLS, "tool_choice": "none", "parallel_tool_calls": False}, {"tool_choice": {"type": "none"}}):
            for read in (self.whole, self.streamed):
                with self.subTest(choice=extra["tool_choice"], read=read.__name__):
                    got = read({"messages": self.MSG, **extra})
                    self.assertEqual(got, (THOUGHT, text, [], "stop"))

    def test_undeclared_calls_without_an_explicit_none(self):
        self.serve(call("unlisted"))
        for extra in ({}, {"tools": [], "tool_choice": "auto"}, {"tools": TOOLS}):
            for read in (self.whole, self.streamed):
                with self.subTest(extra=extra, read=read.__name__):
                    self.assertEqual(read({"messages": self.MSG, **extra}), ("", "", [("unlisted", {})], "tool_calls"))


class ThinkingBudget(Base):
    """The model opens its thinking itself: the budget still caps the engine's passes, so no pass writes past it and the
    next one extends what the engine holds."""
    LONG = "Let me think step by step about the weather. " * 4

    def serve_reply(self, reply):
        self.serve()
        self.svc.engine = self.engine = ContinuingEngine(self.tok, reply + EOT, close=NEXT)

    def test_the_budget_caps_the_pass_that_opens_the_thinking(self):
        self.serve_reply(SELF + self.LONG + NEXT + USER + "It is 4.")
        got = self.whole({"messages": self.MSG, "reasoning_budget_tokens": 40})
        # of the opening only its last token counts as a thought: a second pass writes what the first left of the budget
        self.assertEqual(got, (self.LONG[:39], "It is 4.", [], "stop"))
        written = self.tok.encode(SELF + self.LONG[:39], parse_special=True)
        self.assertEqual(self.engine.caps[:2], [40, len(written) - 40])
        first, second, third = self.engine.prompts
        self.assertEqual(second, first + written[:40])
        self.assertEqual(third, first + written + self.tok.encode(NEXT, parse_special=True))
        self.assertEqual([s.get(REPLY_AT_KEY) for s in self.engine.samplings], [None, len(first), None])

    def test_a_reply_without_thinking_goes_on_after_the_capped_pass(self):
        answer = "It is 4, as two and two make four in every base above four. " * 2
        self.serve_reply(USER + answer)
        got = self.whole({"messages": self.MSG, "reasoning_budget_tokens": 40})
        self.assertEqual(got, ("", answer, [], "stop"))
        self.assertEqual(self.engine.caps[0], 40)
        self.assertEqual(len(self.engine.prompts), 2)               # the capped pass, then the rest in one

    def test_json_over_the_budget_goes_on_under_its_grammar(self):
        answer = json.dumps({"items": [{"city": "Paris", "days": n} for n in range(20)]})
        self.serve_reply(answer)
        form = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
        got = self.whole({"messages": self.MSG, "reasoning_budget_tokens": 40, "response_format": form})
        self.assertEqual(got[1], answer)
        self.assertEqual([s.get(REPLY_AT_KEY) for s in self.engine.samplings], [None, len(self.engine.prompts[0])])

    def test_json_with_tools_keeps_the_commentary_before_a_budget_close(self):
        body = {"messages": self.MSG, "tools": TOOLS, "response_format": {"type": "json_object"}, "reasoning_budget_tokens": 64}
        # The last token of the self header counts towards the budget. The server supplies the following NEXT.
        thought = self.LONG[:63]
        prefix = COMMENTARY + "Checking." + NEXT + SELF + thought + NEXT
        for read in (self.whole, self.streamed):
            with self.subTest(read=read.__name__):
                self.serve_reply(prefix + call("time"))
                self.assertEqual(read(body), (thought, "Checking.", [("time", {})], "tool_calls"))
                first, _, last = self.engine.prompts
                self.assertEqual(last, first + self.tok.encode(prefix, parse_special=True))
                self.assertEqual([s.get(REPLY_AT_KEY) for s in self.engine.samplings], [None, len(first), len(first)])


class JsonAnswer(Base):
    def test_a_turn_that_ends_in_thinking_after_a_call_keeps_the_call(self):
        form = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
        self.serve(call("time") + NEXT + SELF + THOUGHT, call("get_weather", city="Paris", days=2))
        got = self.whole({"messages": self.MSG, "response_format": form, "tools": TOOLS})
        self.assertEqual(got, (THOUGHT, "", [("time", {}), PARIS], "tool_calls"))
        (first, _), (_, sampling) = self.engine.requests
        self.assertEqual(sampling.get(REPLY_AT_KEY), len(first))

    def test_a_thinking_close_before_any_note_or_call_still_allows_json(self):
        body = {"messages": self.MSG, "tools": TOOLS, "response_format": {"type": "json_object"}}
        for choice in ("auto", "none"):
            with self.subTest(choice=choice):
                self.serve(SELF + THOUGHT, USER + '{"n": 4}')
                self.assertEqual(self.whole({**body, "tool_choice": choice}), (THOUGHT, '{"n": 4}', [], "stop"))
                (first, _), (_, sampling) = self.engine.requests
                self.assertEqual(sampling.get(REPLY_AT_KEY), len(first) if choice == "auto" else None)

    def test_the_thinking_comes_first(self):
        form = {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": {"type": "object"}}}
        for got in self.both({"messages": self.MSG, "response_format": form}, SELF + "Easy." + NEXT + USER + '{"n": 4}'):
            self.assertEqual(got, ("Easy.", '{"n": 4}', [], "stop"))
            self.assertNotIn("think", self.engine.requests[-1][1][GRAMMAR_KEY])
        self.serve(USER + '{"n": 4}')
        self.assertEqual(self.whole({"messages": self.MSG, "response_format": form, **NO_THINKING})[1], '{"n": 4}')
        self.assertIs(self.engine.requests[-1][1][GRAMMAR_KEY]["think"], False)


class Thinking(Base):
    def test_a_turn_that_ends_in_its_reasoning_goes_on_to_the_answer(self):
        for got in self.both({"messages": self.MSG}, SELF + "Hm.", USER + "Four."):
            self.assertEqual(got, ("Hm.", "Four.", [], "stop"))
            first, second = self.prompts()
            self.assertEqual(second, first + SELF + "Hm." + EOM + OPENER)

    def test_the_effort_is_the_templates_strength(self):
        for given, want in (({}, 512), ({"reasoning_effort": "none"}, 8), ({"reasoning_effort": "minimal"}, 8),
                            ({"reasoning_effort": "low"}, 8), ({"reasoning_effort": "medium"}, 32),
                            ({"reasoning_effort": "high"}, 256), ({"reasoning_effort": "xhigh"}, 512),
                            ({"reasoning_effort": "max"}, 512), (NO_THINKING, 8)):
            with self.subTest(given=given):
                self.serve(ANSWER)
                self.assertEqual(self.whole({"messages": self.MSG, **given})[:2], ("Easy.", "It is 4."))
                self.assertIn(f"\n\nReasoning strength: {want}.\n\n", self.prompts()[0])

    def test_a_number_is_a_400(self):
        self.serve(ANSWER)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post({"messages": self.MSG, "reasoning_effort": 50})
        with e.exception:
            self.assertEqual(e.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
