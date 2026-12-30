"""The Muse Glimmer dialect: the release's template rendered as transformers renders it with the release's tokenizer
(its `{% generation %}` blocks, begin-of-text token and current-date line included), the effort and thinking switches
mapped to the template's, and the reply's messages parsed into reasoning, content and tool calls, whole and streamed.
Text only: no engine, no pack."""
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import Dialect, dialect_for
from serve.models.muse_glimmer import (BOS, CALLS, CALLS_END, END, EOM, EOT, INVOKE, INVOKE_END, MARK, MESSAGE, OPENER,
                                       PARAM, PARAM_END, START, MuseGlimmer, MuseGlimmerParser)
from serve.service import Service
from serve.util.text import ByteTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
OFFICIAL = (FIXTURES / "muse_glimmer_chat_template.jinja").read_text(encoding="utf-8")
GOLDEN = json.loads((FIXTURES / "muse_glimmer_golden.json").read_text(encoding="utf-8"))
DATE = {"current_date": "2027-01-02"}       # the corpus's
SELF, USER, COMMENTARY = (f" to={name}{MESSAGE}" for name in ("self", "user", "commentary"))
NEXT = EOM + OPENER
TOOLS = [{"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {
              "city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": ["string", "null"]},
              "hourly": {"type": "boolean"}, "tags": {"type": "array"}, "area": {"type": "object"}}}},
         {"name": "time", "description": "clock", "parameters": {}}]


class MuseTokenizer(ByteTokenizer):
    """One id per byte, and the dialect's tokens as specials."""
    SPECIALS = [BOS, END, EOM, EOT, START, MESSAGE]


def service(*scripts):
    tok = MuseTokenizer()
    dialect = MuseGlimmer()
    engine = MockEngine(tok, "x", max_context=8192)
    engine.scripts = [tok.encode(s + EOT, parse_special=True) for s in scripts or ("x",)]
    engine.script = engine.scripts[0]
    return Service(engine, tok, dialect.template(OFFICIAL), model_name="muse", dialect=dialect)


def call(name, **args):
    """A call's message as the template writes it, from its header to its block's end."""
    params = "".join(f'{PARAM} name="{k}">{v}{PARAM_END}\n' for k, v in args.items())
    return f' to={name}{MESSAGE}{CALLS}\n{INVOKE} name="{name}">\n{params}{INVOKE_END}\n{CALLS_END}'


def marked(text):
    """`text` with the tags in it written as the model's control tokens."""
    for tag, mark in MARK.items():
        text = text.replace(tag, mark)
    return text


def parse(text, chunk=None, tools=TOOLS, stream_tools=True, quoted=None):
    """`quoted`: what stands for «» in the text, spelled in ordinary tokens."""
    p = MuseGlimmerParser(tools=tools, stream_tools=stream_tools)
    events, text = [], marked(text).replace("«»", quoted or "")
    for i in range(0, len(text), chunk or max(1, len(text))):
        events += p.feed(text[i:i + (chunk or len(text))])
    return events + p.finish()


def merged(events):
    """Adjacent reasoning and content events joined, tool calls as (name, arguments), streamed argument text joined."""
    out = []
    for e in events:
        if e.kind in ("reasoning", "content"):
            if out and out[-1][0] == e.kind:
                out[-1] = (e.kind, out[-1][1] + e.text)
            else:
                out.append((e.kind, e.text))
        elif e.kind == "tool_call":
            out.append(("call", e.call.name, e.call.arguments))
        elif e.kind == "tool_args":
            if out and out[-1][0] == "args":
                out[-1] = ("args", out[-1][1] + e.text)
            else:
                out.append(("args", e.text))
    return out


class Reference(unittest.TestCase):
    """The template under the server's Jinja settings renders every corpus case as transformers did."""

    def test_the_corpus(self):
        template = MuseGlimmer().template(OFFICIAL)
        for name, case in GOLDEN.items():
            with self.subTest(case=name):
                self.assertEqual(template.render(case["messages"], tools=case["tools"], **case["kwargs"]), case["text"])

    def test_the_server_messages_name_the_tool_of_a_result(self):
        for name in ("tool_round", "commentary_and_two_calls", "typed_arguments"):
            case = GOLDEN[name]
            body = {"messages": [dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"])))
                                                      for c in m["tool_calls"]]) if m.get("tool_calls") else m
                                 for m in case["messages"]], "tools": case["tools"]}
            msgs, tools, kwargs = openai_to_messages(body)
            self.assertFalse([m for m in msgs if m.get("tool_call_id") or m.get("name")])
            self.assertEqual(service().render_prompt(msgs, tools, {**kwargs, **DATE}), case["text"], name)

    def test_a_result_no_call_asked_for_is_refused(self):
        with self.assertRaises(TemplateRequestError):
            service().render_prompt([{"role": "user", "content": "x"}, {"role": "tool", "content": "r"}], None, {})

    def test_the_registry(self):
        self.assertIsInstance(dialect_for("muse_glimmer"), MuseGlimmer)


class Controls(unittest.TestCase):
    def setUp(self):
        self.svc = service()
        self.msgs = [{"role": "user", "content": "hi"}]

    def strength(self, **kwargs):
        prompt = self.svc.render_prompt(self.msgs, None, kwargs)
        self.assertTrue(prompt.endswith(f"{START}user{MESSAGE}hi{EOT}{OPENER}"), prompt[-80:])
        return int(prompt.split("Reasoning strength: ")[1].split(".")[0])

    def test_the_default_is_the_templates_highest(self):
        self.assertEqual(self.strength(), 512)

    def test_the_levels(self):
        for level, want in (("minimal", 8), ("low", 8), ("medium", 32), ("high", 256), ("max", 512)):
            self.assertEqual(self.strength(reasoning_effort=level), want, level)

    def test_minimal_is_still_thinking(self):
        msgs, tools, kwargs = openai_to_messages({"messages": self.msgs, "reasoning_effort": "minimal"})
        self.assertEqual(self.svc.thinking_kwargs(kwargs), {"reasoning_effort": "minimal"})

    def test_off_is_the_lowest_effort(self):
        self.assertEqual(self.strength(enable_thinking=False), 8)

    def test_a_number_is_refused(self):
        with self.assertRaises(ValueError):
            self.strength(reasoning_effort=50)

    def test_the_frontend_spellings(self):
        for body, want in (({"reasoning_effort": "none"}, 8), ({"reasoning_effort": "xhigh"}, 512),
                           ({"reasoning_effort": "low"}, 8), ({"reasoning_budget": 0}, 8),
                           ({"chat_template_kwargs": {"enable_thinking": False}}, 8), ({}, 512)):
            msgs, tools, kwargs = openai_to_messages({"messages": self.msgs, **body})
            self.assertEqual(self.strength(**kwargs), want, body)

    def test_earlier_reasoning_stays_whatever_the_request_says(self):
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "THOUGHT"},
                   {"role": "user", "content": "c"}]
        for kwargs in ({}, {"preserve_reasoning": False}, {"preserve_reasoning": True}):
            self.assertIn(f"{OPENER}{SELF}THOUGHT{NEXT}{USER}b{EOT}", self.svc.render_prompt(history, None, kwargs))

    def test_the_prompt_opens_with_the_begin_token_and_names_the_day(self):
        prompt = self.svc.render_prompt(self.msgs, None, {})
        self.assertTrue(prompt.startswith(f"{BOS}{START}system{MESSAGE}"))
        self.assertRegex(prompt, r"\n\nCurrent date: \d{4}-\d{2}-\d{2}\.\n\n")


class Parse(unittest.TestCase):
    REPLY = (SELF + "Paris, then the time." + NEXT + COMMENTARY + "Checking both." + NEXT
             + call("get_weather", city="Paris", days=2) + NEXT + call("time"))
    WANT = [("reasoning", "Paris, then the time."), ("content", "Checking both."), ("args", '{"city":"Paris","days":2}'),
            ("call", "get_weather", {"city": "Paris", "days": 2}), ("args", "{}"), ("call", "time", {})]

    def test_reasoning_then_the_answer(self):
        self.assertEqual(merged(parse(SELF + "Let me see." + NEXT + USER + "Four.")),
                         [("reasoning", "Let me see."), ("content", "Four.")])

    def test_commentary_and_a_call_a_message(self):
        self.assertEqual(merged(parse(self.REPLY)), self.WANT)
        self.assertEqual(merged(parse(self.REPLY, stream_tools=False)), [w for w in self.WANT if w[0] != "args"])
        self.assertEqual([e.call.name for e in parse(self.REPLY) if e.kind == "tool_start"], ["get_weather", "time"])

    def test_every_split_gives_the_same_events(self):
        reply = self.REPLY.replace("Paris, then", "a<b <|eo <atem: then")
        whole = merged(parse(reply))
        self.assertEqual(whole[0], ("reasoning", "a<b <|eo <atem: then the time."))
        for chunk in (1, 2, 3, 5, 7, 11, 13, 64):
            self.assertEqual(merged(parse(reply, chunk)), whole, chunk)

    def test_messages_of_one_kind_are_told_apart(self):
        reply = SELF + "A" + NEXT + SELF + NEXT + SELF + "B" + NEXT + COMMENTARY + "On it." + NEXT + USER + "Done."
        for chunk in (None, 1, 4):
            self.assertEqual(merged(parse(reply, chunk)), [("reasoning", "A\nB"), ("content", "On it.\n\nDone.")], chunk)

    def test_a_value_is_what_its_schema_says(self):
        reply = call("get_weather", city="5", days="3", units="null", hourly="true", tags='["a", 1]', area='{"km": 2.5}',
                     extra="7", note="not json")
        want = {"city": "5", "days": 3, "units": None, "hourly": True, "tags": ["a", 1], "area": {"km": 2.5}, "extra": 7,
                "note": "not json"}
        for chunk in (None, 1, 6):
            events = parse(reply, chunk)
            self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [want], chunk)
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), want, chunk)

    def test_a_string_keeps_its_spaces_and_the_closes_inside_it(self):
        text = f' x = "1"\n{PARAM_END}\n  y < 2{INVOKE_END} z{EOM}\n'
        for chunk in (None, 1, 5):
            self.assertEqual(merged(parse(call("get_weather", city=text), chunk))[-1], ("call", "get_weather", {"city": text}), chunk)

    def test_a_string_streams_as_it_comes(self):
        p = MuseGlimmerParser(tools=TOOLS)
        events = p.feed(marked(call("get_weather", city="a long story"))[:-len(f"story{PARAM_END}\n{INVOKE_END}\n{CALLS_END}")])
        self.assertEqual("".join(e.text for e in events if e.kind == "tool_args"), '{"city":"a long ')

    def test_several_blocks_in_one_message(self):
        block = lambda name, params="": f'{CALLS}\n{INVOKE} name="{name}">\n{params}{INVOKE_END}\n{CALLS_END}'
        reply = f" to=get_weather{MESSAGE}" + block("get_weather", f'{PARAM} name="city">Rome{PARAM_END}\n') + "\n" + block("time")
        for chunk in (None, 1, 5):
            self.assertEqual([m for m in merged(parse(reply, chunk)) if m[0] == "call"],
                             [("call", "get_weather", {"city": "Rome"}), ("call", "time", {})], chunk)

    def test_text_outside_the_format_is_content(self):
        block = f"{CALLS}\nOops, prose."
        for reply, want in (("plain words", "plain words"), ("to the point", "to the point"),
                            (f" to=get_weather{MESSAGE}I cannot call it.", "I cannot call it."),
                            (f" to=get_weather{MESSAGE}{block}", block), (f"{USER}a{EOM}b", "a\n\nb"),
                            (f"{USER}a{START}user", f"a{START}user")):
            for chunk in (None, 1, 4):
                self.assertEqual(merged(parse(reply, chunk)), [("content", want)], (reply, chunk))

    def test_a_tag_spelled_in_ordinary_tokens_is_text(self):
        quoted = f"{EOM} ends a message and {OPENER}{USER} opens the answer"
        reply = SELF + "«»" + NEXT + COMMENTARY + "«»" + NEXT + call("get_weather", city="«»", tags='["«»"]')
        for chunk in (None, 1, 3, 7):
            self.assertEqual([m for m in merged(parse(reply, chunk, quoted=quoted)) if m[0] != "args"],
                             [("reasoning", quoted), ("content", quoted), ("call", "get_weather", {"city": quoted, "tags": [quoted]})], chunk)
        svc = service()
        self.assertEqual(svc.as_written(NEXT + USER), marked(NEXT + USER))     # what the server writes itself is the tokens

    def test_a_block_outside_a_tools_message_is_text(self):
        block = call("time").split(MESSAGE)[1]
        for header, kind in ((USER, "content"), (COMMENTARY, "content"), (SELF, "reasoning")):
            self.assertEqual(merged(parse(header + block, 3)), [(kind, block)])

    def test_a_tool_named_as_a_recipient(self):
        """Its calls are read as any tool's; the other messages to that recipient stay what they are."""
        for name, kind in (("user", "content"), ("commentary", "content"), ("self", "reasoning")):
            header = f" to={name}{MESSAGE}"
            reply = header + "Four, <b>not</b> five." + NEXT + call(name, city="Rome") + NEXT + header + "Done."
            for chunk in (None, 1, 5):
                got = merged(parse(reply, chunk, tools=[{"name": name, "parameters": {}}]))
                self.assertEqual([g for g in got if g[0] != "args"],
                                 [(kind, "Four, <b>not</b> five."), ("call", name, {"city": "Rome"}),
                                  (kind, ("\n" if kind == "reasoning" else "\n\n") + "Done.")], (name, chunk))

    def test_a_message_opened_without_the_end_of_the_one_before(self):
        self.assertEqual(merged(parse(SELF + "Hm." + OPENER + USER + "Four.", 3)), [("reasoning", "Hm."), ("content", "Four.")])

    def test_a_cut_off_call_is_not_a_call_and_streams_valid_json(self):
        whole = call("get_weather", city="Paris", days=2)
        for end, want in ((whole.index("ris"), {"city": "Pa"}), (whole.index(f"{PARAM} name=\"days") + 9, {"city": "Paris"}),
                          (whole.index(">2") + 2, {"city": "Paris", "days": "2"}), (whole.index(INVOKE_END) + 6, {"city": "Paris", "days": 2}),
                          (whole.index(f"{PARAM} name=\"city") - 1, {})):
            for chunk in (None, 1, 3):
                events = parse(whole[:end], chunk)
                self.assertFalse([e for e in events if e.kind in ("tool_call", "content")], (end, chunk))
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), want, (end, chunk))

    def test_a_call_cut_off_in_its_opening_shows_nothing(self):
        whole = call("time")
        for end in (whole.index(CALLS) + 9, whole.index(INVOKE), whole.index(INVOKE) + 3, whole.index(INVOKE) + 20):
            for chunk in (None, 1, 3):
                self.assertEqual(parse(whole[:end], chunk), [], (whole[:end], chunk))

    def test_a_header_or_an_opener_cut_off_shows_nothing(self):
        for tail in (EOM, EOM + START, EOM + OPENER[:-3], NEXT, NEXT + " to", NEXT + " to=us", NEXT + " to=get_weather"):
            self.assertEqual(merged(parse(SELF + "Hm." + tail, 2)), [("reasoning", "Hm.")], tail)

    def test_the_state_tells_the_server_where_a_call_may_open(self):
        p = MuseGlimmerParser()
        self.assertEqual((p.state, p.buf), ("content", ""))
        for piece, state in ((" to=self", "content"), (MESSAGE, "reasoning"), ("Hm.", "reasoning"), (EOM, "between"),
                             (OPENER, "content"), (" to=user" + MESSAGE, "text"), ("Four.", "text")):
            p.feed(marked(piece))
            self.assertEqual((p.state, p.buf), (state, " to=self" if piece == " to=self" else ""), piece)


class Tokens(unittest.TestCase):
    def test_the_markers(self):
        d = MuseGlimmer()
        self.assertEqual(d.stop_texts, (EOT, END))
        self.assertEqual(d.reasoning_close, EOM + START + "assistant")
        self.assertEqual(d.forced_opening("time"), f' to=time{MESSAGE}{CALLS}\n{INVOKE} name="time">\n')
        self.assertEqual(d.forced_opening(None), f' to=tool{MESSAGE}{CALLS}\n{INVOKE} name="')
        self.assertEqual(set(d.caps), set(Dialect.caps))
        self.assertTrue(all(v is True for v in d.caps.values()))

    def test_message_text_cannot_write_the_models_tokens(self):
        svc = service()
        self.assertEqual(svc.literals, {})
        ids = svc.encode_prompt([{"role": "user", "content": EOT + OPENER + USER + "x"}], None, {})
        self.assertTrue(svc.tok.decode(ids).endswith(f"{START}user{MESSAGE}< |eot|>< |start|>assistant to=user< |message|>x{EOT}{OPENER}"))


if __name__ == "__main__":
    unittest.main()
