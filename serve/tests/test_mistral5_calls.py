"""Mistral 5 replies through the OpenAI-compatible server against a scripted engine (no GPU, no pack): the reasoning in
`reasoning_content`, the answer in `content`, one or several `[TOOL_CALLS]name[ARGS]{json}` calls as `tool_calls` whole and
streamed, the tool results of a follow-up turn in the prompt, tool_choice, and the effort mapping."""
import json
import unittest
import urllib.request

from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY
from serve.engine.mock import MockEngine
from serve.engine.process import AHEAD_KEY, OPENING_KEY, REPLY_AT_KEY, ProcessEngine
from serve.handler import serve
from serve.models import STATED_SCHEMA
from serve.models.mistral5 import EOS, MARK, Mistral5, Mistral5Template
from serve.service import Service
from serve.util.text import ByteTokenizer

SPECIALS = ["<s>", EOS, "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]",
            "[TOOL_CALLS]", "[ARGS]", "[IMG]"]


class Tok(ByteTokenizer):
    SPECIALS = SPECIALS


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "time", "description": "clock", "parameters": {"type": "object", "properties": {}}}}]
ONE = '[THINK]The user wants the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
TWO = ONE + '[TOOL_CALLS]time[ARGS]{}'
ANSWER = "[THINK]Easy.[/THINK]It is 4."


class Base(unittest.TestCase):
    def serve(self, *scripts, dialect=None):
        tok = Tok()
        self.engine = MockEngine(tok, "x", max_context=8192)
        self.engine.scripts = [tok.encode(s + EOS, parse_special=True) for s in scripts]
        self.engine.script = self.engine.scripts[0]
        dialect = dialect or Mistral5()
        svc = Service(self.engine, tok, dialect.template(""), model_name="m5", dialect=dialect)
        self.httpd = serve(svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.tok = tok
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, body, stream=False):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({"model": "m5", "max_tokens": 200, **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode()
        return raw if stream else json.loads(raw)

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    def streamed(self, body):
        """-> (reasoning, content, [(name, arguments text)], finish)"""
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
        return reasoning, content, [(names[i], args[i]) for i in sorted(names)], finish


class ContinuingEngine(MockEngine):
    """Writes one reply over several passes: each pass goes on where its prompt ends, or after the reply's own `close`
    once the server has closed the thinking. Records the prompts, the caps and the sampling."""

    def __init__(self, tok, reply, close="[/THINK]"):
        super().__init__(tok, "x", max_context=8192)
        self.reply = tok.encode(reply, parse_special=True)
        self.close = tok.encode(close, parse_special=True)
        self.prompts, self.caps, self.samplings, self.first = [], [], [], None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        self.caps.append(max_new)
        self.samplings.append(dict(sampling or {}))
        if self.first is None:
            self.first = len(ids)
        held = list(ids[self.first:])
        at = len(held)
        if self.reply[:at] != held:
            size = len(self.close)
            at = next(i for i in range(len(self.reply)) if self.reply[i:i + size] == self.close) + size
        rest = self.reply[at:]
        for t in rest[:max_new]:
            if cancel.is_set():
                return
            yield t


class ThinkingBudget(Base):
    """The model opens its thinking itself: the budget still caps the engine's passes, so no pass writes past it."""
    MSG = [{"role": "user", "content": "2+2?"}]
    THOUGHT = "Let me think step by step about two plus two. " * 4

    def serve_reply(self, reply):
        tok = Tok()
        self.engine = ContinuingEngine(tok, reply + EOS)
        dialect = Mistral5()
        svc = Service(self.engine, tok, dialect.template(""), model_name="m5", dialect=dialect)
        self.httpd = serve(svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.tok = tok
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def test_the_budget_caps_the_pass_that_opens_the_thinking(self):
        """The first pass asks for the budget's tokens only, the opening among them: the engine stops on the last one
        and the next pass extends what it holds."""
        self.serve_reply("[THINK]" + self.THOUGHT + "[/THINK]It is 4.")
        m = self.post({"messages": self.MSG, "reasoning_budget_tokens": 20})["choices"][0]["message"]
        self.assertEqual((m["reasoning_content"], m["content"]), (self.THOUGHT[:19], "It is 4."))
        self.assertEqual(self.engine.caps[0], 20)
        first, second = self.engine.prompts
        kept = self.tok.encode("[THINK]", parse_special=True) + self.tok.encode(self.THOUGHT[:19])
        self.assertEqual(second, first + kept + self.tok.encode("[/THINK]", parse_special=True))

    def test_a_reply_without_thinking_goes_on_after_the_capped_pass(self):
        answer = "It is 4, as two and two make four in every base above four. " * 2
        self.serve_reply(answer)
        m = self.post({"messages": self.MSG, "reasoning_budget_tokens": 20})["choices"][0]["message"]
        self.assertEqual(m["content"], answer)
        self.assertEqual(self.engine.caps[0], 20)
        self.assertEqual(len(self.engine.prompts), 2)       # the capped pass, then the rest in one

    def test_json_over_the_budget_goes_on_under_its_grammar(self):
        """The pass after the capped one says where the reply starts, so its grammar does not start over inside it."""
        answer = json.dumps({"items": [{"city": "Paris", "days": n} for n in range(20)]})
        self.serve_reply(answer)
        form = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
        body = {"messages": self.MSG, "max_tokens": 4000, "reasoning_budget_tokens": 20, "response_format": form}
        self.assertEqual(self.post(body)["choices"][0]["message"]["content"], answer)
        self.assertEqual([s.get(REPLY_AT_KEY) for s in self.engine.samplings], [None, len(self.engine.prompts[0])])


class Replies(Base):
    MSG = [{"role": "user", "content": "weather in Paris and the time?"}]

    def test_reasoning_and_answer_split(self):
        self.serve(ANSWER)
        m = self.post({"messages": self.MSG})["choices"][0]
        self.assertEqual((m["message"]["reasoning_content"], m["message"]["content"], m["finish_reason"]), ("Easy.", "It is 4.", "stop"))
        self.assertEqual(self.streamed({"messages": self.MSG})[:2], ("Easy.", "It is 4."))

    def test_one_call_whole_and_streamed(self):
        self.serve(ONE)
        c = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]
        self.assertEqual(c["finish_reason"], "tool_calls")
        self.assertEqual(c["message"]["reasoning_content"], "The user wants the weather.")
        (call,) = c["message"]["tool_calls"]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])), ("get_weather", {"city": "Paris"}))
        reasoning, content, calls, finish = self.streamed({"messages": self.MSG, "tools": TOOLS})
        self.assertEqual((reasoning, content, finish), ("The user wants the weather.", "", "tool_calls"))
        self.assertEqual([(n, json.loads(a)) for n, a in calls], [("get_weather", {"city": "Paris"})])

    def test_several_calls_whole_and_streamed(self):
        self.serve(TWO)
        calls = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]["tool_calls"]
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls],
                         [("get_weather", {"city": "Paris"}), ("time", {})])
        self.assertEqual(len({c["id"] for c in calls}), 2)
        streamed = self.streamed({"messages": self.MSG, "tools": TOOLS})[2]
        self.assertEqual([(n, json.loads(a)) for n, a in streamed], [("get_weather", {"city": "Paris"}), ("time", {})])

    def write(self, *pieces):
        """The engine's reply: a tag alone in its piece is its control token, any other text ordinary tokens."""
        self.serve("x")
        self.engine.script = [t for p in (*pieces, EOS) for t in self.tok.encode(p, parse_special=p in SPECIALS)]
        self.engine.scripts = [self.engine.script]

    def test_arguments_that_quote_a_call(self):
        """The tags as ordinary text inside a string neither end the call nor open another."""
        args = {"path": "notes.md", "content": "example: [TOOL_CALLS]foo[ARGS]{} and [/THINK]"}
        reply = ("[THINK]", "It ends with [/THINK], quoted.", "[/THINK]", "[TOOL_CALLS]", "get_weather", "[ARGS]", json.dumps(args))
        body = {"messages": self.MSG, "tools": TOOLS, "max_tokens": 1000}
        self.write(*reply)
        c = self.post(body)["choices"][0]
        self.assertEqual((c["finish_reason"], c["message"]["content"]), ("tool_calls", None))
        self.assertEqual(c["message"]["reasoning_content"], "It ends with [/THINK], quoted.")
        (call,) = c["message"]["tool_calls"]
        self.assertEqual(json.loads(call["function"]["arguments"]), args)
        self.write(*reply)
        self.assertEqual(self.streamed(body),
                         ("It ends with [/THINK], quoted.", "", [("get_weather", json.dumps(args))], "tool_calls"))

    def test_a_call_the_token_limit_cuts_off(self):
        reply = ("[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Paris"}')
        cap = {"max_tokens": 1 + len("get_weather") + 1 + len('{"city": "Pa')}
        body = {"messages": self.MSG, "tools": TOOLS, **cap}
        self.write(*reply)
        self.assertEqual(self.streamed(body), ("", "", [("get_weather", '{"city": "Pa"}')], "length"))
        self.write(*reply)
        c = self.post(body)["choices"][0]
        self.assertEqual((c["finish_reason"], c["message"]["content"]), ("length", None))
        self.write(*reply)
        req = urllib.request.Request(self.base + "/v1/responses", headers={"Content-Type": "application/json"}, data=json.dumps(
            {"model": "m5", "input": "x", "max_output_tokens": cap["max_tokens"],
             "tools": [{"type": "function", **t["function"]} for t in TOOLS]}).encode())
        with urllib.request.urlopen(req, timeout=20) as r:
            got = json.load(r)
        self.assertEqual([(i["type"], i["status"]) for i in got["output"]], [("function_call", "incomplete")])

    def test_a_tokenizer_that_reads_the_thinking_tags_in_any_text(self):
        """The release's tokenizer has them as user-defined tokens, which encode the same with special parsing off."""
        class UserDefined(Tok):
            def encode(self, text, parse_special=True):
                return super().encode(text, parse_special=parse_special or text in ("[THINK]", "[/THINK]"))
        svc = Service(MockEngine(UserDefined(), "x"), UserDefined(), Mistral5Template(), model_name="m5", dialect=Mistral5())
        self.assertEqual(svc.marks, {svc.tok.encode(tag)[0]: mark for tag, mark in MARK.items()})

    def test_tool_results_in_a_follow_up_turn(self):
        self.serve(ONE, "[THINK]Done.[/THINK]Sunny in Paris.")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": first["content"], "reasoning_content": first["reasoning_content"],
                            "tool_calls": first["tool_calls"]},
                           {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"], "content": "Sunny, 21C"}]
        r = self.post({"messages": msgs, "tools": TOOLS})["choices"][0]["message"]
        self.assertEqual(r["content"], "Sunny in Paris.")
        text = self.prompt()
        self.assertIn('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]Sunny, 21C[/TOOL_RESULTS]', text)
        self.assertIn("[AVAILABLE_TOOLS]", text)

    def test_several_results_in_one_turn(self):
        self.serve(TWO, "ok")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": None, "tool_calls": first["tool_calls"]}] + [
            {"role": "tool", "tool_call_id": c["id"], "content": r} for c, r in zip(first["tool_calls"], ("Sunny", "noon"))]
        self.post({"messages": msgs, "tools": TOOLS})
        self.assertIn("</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS][TOOL_RESULTS]noon[/TOOL_RESULTS]", self.prompt())

    def test_tool_choice_required_opens_the_call(self):
        for choice, script, ends in (("required", 'get_weather[ARGS]{"city": "Rome"}', "[TOOL_CALLS]"),
                                     ({"type": "function", "function": {"name": "get_weather"}}, '{"city": "Rome"}',
                                      "[TOOL_CALLS]get_weather[ARGS]")):
            with self.subTest(choice=choice):
                self.serve(script)
                c = self.post({"messages": self.MSG, "tools": TOOLS, "tool_choice": choice,
                               "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]
                self.assertEqual(c["finish_reason"], "tool_calls", c)
                self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Rome"})
                self.assertTrue(self.prompt().endswith(ends), self.prompt()[-60:])

    def test_tool_choice_none_offers_no_tools(self):
        self.serve(ANSWER)
        self.post({"messages": self.MSG, "tools": TOOLS, "tool_choice": "none"})
        self.assertNotIn("[AVAILABLE_TOOLS]", self.prompt())

    def test_none_keeps_calls_and_the_following_answer_as_text(self):
        reply = TWO + "\nDone."
        self.serve(reply)
        body = {"messages": self.MSG, "tools": TOOLS, "tool_choice": "none", "parallel_tool_calls": False}
        answer = reply.split("[/THINK]")[1]
        choice = self.post(body)["choices"][0]
        self.assertFalse(choice["message"].get("tool_calls"))
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), (answer, "stop"))
        self.assertEqual(self.streamed(body), ("The user wants the weather.", answer, [], "stop"))


class Opening(Base):
    """The pass that starts a thinking reply names the token it opens with, which the engine reads ahead as a guess."""
    MSG = [{"role": "user", "content": "x"}]

    def opening(self, **kw):
        self.serve(ANSWER)
        self.post({"messages": self.MSG, **kw})
        return self.engine.requests[-1][1].get(OPENING_KEY)

    def test_a_thinking_reply_names_it(self):
        self.assertEqual(self.opening(), self.tok.encode("[THINK]", parse_special=True)[0])
        self.assertEqual(self.opening(tools=TOOLS), self.tok.encode("[THINK]", parse_special=True)[0])

    def test_a_reply_that_cannot_think_names_none(self):
        self.assertIsNone(self.opening(chat_template_kwargs={"enable_thinking": False}))

    def test_json_thinks_first_unless_the_request_says_no(self):
        """The grammar takes the thinking the model opens itself, and hears of a request that has it off."""
        form = {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": {"type": "object"}}}
        self.assertEqual(self.opening(response_format=form), self.tok.encode("[THINK]", parse_special=True)[0])
        self.assertNotIn("think", self.engine.requests[-1][1][GRAMMAR_KEY])
        self.assertIsNone(self.opening(response_format=form, chat_template_kwargs={"enable_thinking": False}))
        self.assertIs(self.engine.requests[-1][1][GRAMMAR_KEY]["think"], False)

    def test_gen_line(self):
        self.assertEqual(ProcessEngine.opening_key({OPENING_KEY: 34}), " opening=34")
        self.assertEqual(ProcessEngine.opening_key({}), "")
        self.assertNotIn("opening", ProcessEngine.sampling_keys({OPENING_KEY: 34}))


class Ahead(Base):
    """The pass that ends a reply names how a next prompt goes on after it, which the engine reads once the reply ends."""
    MSG = [{"role": "user", "content": "x"}]

    def ids(self, *tags):
        return tuple(self.tok.encode(t, parse_special=True)[0] for t in tags)

    def test_a_reply_names_its_end_and_the_turns_that_follow(self):
        self.serve(ANSWER)
        self.post({"messages": self.MSG})
        self.assertEqual(self.engine.requests[-1][1].get(AHEAD_KEY), self.ids(EOS, "[INST]", "[TOOL_CALLS]", "[TOOL_RESULTS]"))

    def test_a_dialect_that_names_no_next_turn_sends_none(self):
        class Silent(Mistral5):
            next_turn = ()
        self.serve(ANSWER, dialect=Silent())
        self.post({"messages": self.MSG})
        self.assertNotIn(AHEAD_KEY, self.engine.requests[-1][1])

    def test_a_tokenizer_without_one_of_the_tokens_sends_none(self):
        class Other(Mistral5):
            next_turn = (EOS, "[NO_SUCH_TOKEN]")
        self.serve(ANSWER, dialect=Other())
        self.post({"messages": self.MSG})
        self.assertNotIn(AHEAD_KEY, self.engine.requests[-1][1])

    def test_gen_line(self):
        self.assertEqual(ProcessEngine.ahead_key({AHEAD_KEY: (2, 3, 14, 8)}), " ahead=2,3,14,8")
        self.assertEqual(ProcessEngine.ahead_key({AHEAD_KEY: (2, 3)}), " ahead=2,3")
        self.assertEqual(ProcessEngine.ahead_key({AHEAD_KEY: ()}), "")
        self.assertEqual(ProcessEngine.ahead_key({}), "")
        self.assertNotIn("ahead", ProcessEngine.sampling_keys({AHEAD_KEY: (2, 3)}))


class Effort(Base):
    def effort(self, **kw):
        self.serve(ANSWER)
        self.post({"messages": [{"role": "user", "content": "x"}], **kw})
        text = self.prompt()
        return json.loads(text.split("[MODEL_SETTINGS]")[1].split("[/MODEL_SETTINGS]")[0])["reasoning_effort"]

    def test_levels(self):
        for given, want in (({}, "high"), ({"reasoning_effort": "low"}, "low"), ({"reasoning_effort": "minimal"}, "low"),
                            ({"reasoning_effort": "medium"}, "high"), ({"reasoning_effort": "high"}, "high"),
                            ({"reasoning_effort": "xhigh"}, "max"), ({"reasoning_effort": "max"}, "max"),
                            ({"chat_template_kwargs": {"enable_thinking": False}}, "low")):
            with self.subTest(given=given):
                self.assertEqual(self.effort(**given), want)

    def test_a_number_is_refused(self):
        self.serve(ANSWER)
        with self.assertRaises(Exception):
            self.post({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 5})


class StatedSchema(Base):
    """A json_schema format is stated at the start of the system prompt, as Mistral's API does, on every protocol."""
    SCHEMA = {"type": "object", "properties": {"zahl": {"type": "integer"}, "größe": {"enum": ["[INST]"]}}}
    FORM = {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": SCHEMA}}
    STATED = "[SYSTEM_PROMPT]" + STATED_SCHEMA + json.dumps(SCHEMA, ensure_ascii=False)

    def sent(self, path, **body):
        req = urllib.request.Request(self.base + path, data=json.dumps({"model": "m5", **body}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)

    def test_chat(self):
        self.serve(ANSWER)
        user = {"role": "user", "content": "x"}
        self.post({"messages": [user], "response_format": self.FORM})
        self.assertIn(self.STATED + "[/SYSTEM_PROMPT]", self.prompt())
        for system in ("Be brief.", [{"type": "text", "text": "Be brief."}]):
            self.post({"messages": [{"role": "system", "content": system}, user], "response_format": self.FORM})
            self.assertIn(self.STATED + "\n\nBe brief.[/SYSTEM_PROMPT]", self.prompt())
            self.assertEqual(self.prompt().count("[SYSTEM_PROMPT]"), 1)
        inst = self.tok.encode("[INST]", parse_special=True)[0]
        self.assertEqual(list(self.engine.last_prompt).count(inst), 1)        # the schema's own is text

    def test_other_formats_leave_the_prompt_alone(self):
        self.serve(ANSWER)
        for form in (None, {"type": "text"}, {"type": "json_object"}):
            self.post({"messages": [{"role": "user", "content": "x"}], "response_format": form})
            self.assertNotIn("[SYSTEM_PROMPT]", self.prompt())

    def test_responses_and_messages(self):
        self.serve(ANSWER)
        self.sent("/v1/responses", input="x", instructions="Be brief.", max_output_tokens=200,
                  text={"format": {"type": "json_schema", "name": "a", "schema": self.SCHEMA}})
        self.assertIn(self.STATED + "\n\nBe brief.[/SYSTEM_PROMPT]", self.prompt())
        body = {"system": "Be brief.", "messages": [{"role": "user", "content": "x"}],
                "output_config": {"format": {"type": "json_schema", "schema": self.SCHEMA}}}
        self.sent("/v1/messages", max_tokens=200, **body)
        self.assertIn(self.STATED + "\n\nBe brief.[/SYSTEM_PROMPT]", self.prompt())
        self.assertEqual(self.sent("/v1/messages/count_tokens", **body)["input_tokens"], len(self.engine.last_prompt))


class Prompt(unittest.TestCase):
    def test_tools_and_settings_come_before_the_first_user_turn(self):
        out = Mistral5Template().render([{"role": "system", "content": "S"}, {"role": "user", "content": "x"}],
                                        tools=[t["function"] for t in TOOLS])
        self.assertLess(out.index("[AVAILABLE_TOOLS]"), out.index("[MODEL_SETTINGS]"))
        self.assertLess(out.index("[MODEL_SETTINGS]"), out.index("[INST]"))


if __name__ == "__main__":
    unittest.main()
