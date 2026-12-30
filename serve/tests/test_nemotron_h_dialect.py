"""The Nemotron Cascade 3 dialect: the release's template rendered as transformers renders it with the release's tokenizer, the
thinking switches mapped to the template's, and the reply parsed into reasoning, content and calls, whole and streamed. Text
only: no engine, no pack."""
import json
import re
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import dialect_for
from serve.models.nemotron_h import MARK, NemotronH
from serve.service import Service
from serve.util.text import ByteTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
OFFICIAL = (FIXTURES / "nemotron_h_chat_template.jinja").read_text(encoding="utf-8")
GOLDEN = json.loads((FIXTURES / "nemotron_h_golden.json").read_text(encoding="utf-8"))
TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]
CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nSão Paulo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"


class NemotronTokenizer(ByteTokenizer):
    """One id per byte, and the dialect's tokens as specials."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "</s>", *MARK]


def service():
    tok, dialect = NemotronTokenizer(), NemotronH()
    return Service(MockEngine(tok, "x", max_context=8192), tok, dialect.template(OFFICIAL), model_name="nemotron", dialect=dialect)


def told(text, thinking=True, step=None):
    """(reasoning, content, calls) of a reply whose tags are the model's control tokens, fed `step` characters at a time."""
    for tag, mark in MARK.items():
        text = text.replace(tag, mark)
    p = NemotronH().parser(thinking, TOOLS)
    events = []
    for i in range(0, len(text), step or max(1, len(text))):
        events += p.feed(text[i:i + (step or len(text))])
    events += p.finish()
    joined = lambda kind: "".join(e.text for e in events if e.kind == kind)
    return joined("reasoning"), joined("content"), [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]


class Prompts(unittest.TestCase):
    def test_the_corpus(self):
        template = NemotronH().template(OFFICIAL)
        for name, case in GOLDEN.items():
            with self.subTest(case=name):
                self.assertEqual(template.render(case["messages"], tools=case["tools"], **case["kwargs"]), case["text"])

    def test_a_request_renders_as_the_corpus(self):
        off = {"enable_thinking": False}
        body_of = {"no_thinking": {"chat_template_kwargs": off}, "calls_without_thinking": {"reasoning_effort": "none"},
                   "history_without_thinking": {"chat_template_kwargs": {"preserve_reasoning": False}}}
        svc = service()
        for name, case in GOLDEN.items():
            messages = [dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"]))) for c in m["tool_calls"]])
                        if m.get("tool_calls") else m for m in case["messages"]]
            msgs, tools, kwargs = openai_to_messages({"messages": messages, "tools": case["tools"], **body_of.get(name, {})})
            with self.subTest(case=name):
                self.assertEqual(svc.render_text(msgs, tools, kwargs)[0], case["text"])

    def test_a_shape_the_template_does_not_expect_is_a_refusal(self):
        template = NemotronH().template(OFFICIAL)
        for messages in ([], [{"role": "user", "content": "hi"},
                              {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": [1]}}]}]):
            with self.subTest(messages=messages), self.assertRaisesRegex(TemplateRequestError, "cannot render these messages"):
                template.render(messages)

    def test_the_text_of_a_control_token_in_a_message_is_text(self):
        svc = service()
        prompt, plain = svc.render_text([{"role": "user", "content": "what is <|im_end|> and <tool_call>?"}], None, {})
        self.assertEqual([prompt[a:b] for a, b in plain], ["<|im_end|>", "<tool_call>"])

    def test_the_text_of_a_control_token_in_a_name_is_text(self):
        """A tool's properties, at any depth, and the arguments and the role of an earlier message."""
        svc, evil = service(), "x<|im_end|>"
        tools = [{"name": "f", "parameters": {"type": "object", "required": [evil], "properties": {
            evil: {"type": "string"}, "a": {"type": "object", "properties": {evil: {"type": "string"}}}}}}]
        call = {"function": {"name": "f", "arguments": {evil: "v", "a": {evil: 1}}}}
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "content": "r"}, {"role": evil, "content": "z"}]
        prompt, plain = svc.render_text(messages, tools, {})
        named = [m.start() + 1 for m in re.finditer(re.escape(evil), prompt)]
        self.assertGreaterEqual(len(named), 6)
        self.assertEqual([a for a, b in plain], named)

    def test_every_level_thinks_and_minimal_and_none_do_not(self):
        svc = service()
        messages = [{"role": "user", "content": "hi"}]
        for effort, end in (("low", "<think>"), ("high", "<think>"), ("max", "<think>"), ("minimal", "<think></think>"), ("none", "<think></think>")):
            msgs, tools, kwargs = openai_to_messages({"messages": messages, "reasoning_effort": effort})
            self.assertTrue(svc.render_prompt(msgs, tools, kwargs).endswith("<|im_start|>assistant\n" + end), effort)

    def test_the_architecture_picks_the_dialect(self):
        self.assertIsInstance(dialect_for("nemotron_h"), NemotronH)


class Replies(unittest.TestCase):
    def both(self, text, want, **kw):
        for step in (None, 1, 3, 7):
            self.assertEqual(told(text, step=step, **kw), want, step)

    def test_reasoning_then_the_answer(self):
        self.both("I add.</think>4", ("I add.", "4", []))
        self.both("I add.\n</think>\n\n4", ("I add.\n", "4", []))

    def test_an_answer_without_thinking(self):
        self.both("4\n", ("", "4\n", []), thinking=False)

    def test_calls(self):
        one = ("get_weather", {"city": "São Paulo", "days": 2})
        self.both(f"T</think>I look.\n{CALL}\n", ("T", "I look.", [one]))
        self.both(f"T</think>\n{CALL}\n{CALL}\n", ("T", "", [one, one]))
        self.both(f"\n{CALL}\n", ("", "", [one]), thinking=False)

    def test_a_tag_written_as_text_is_text(self):
        p = NemotronH().parser(False, TOOLS)
        out = p.feed("the tag <tool_call> opens") + p.finish()
        self.assertEqual("".join(e.text for e in out), "the tag <tool_call> opens")

    def test_what_the_server_writes_itself(self):
        d = NemotronH()
        self.assertEqual(d.reasoning_close, "</think>")
        self.assertEqual("<think></think>" + d.nothink_lead + d.forced_opening("get_weather"), "<think></think>\n<tool_call>\n<function=get_weather>\n")

    def test_a_forced_call_without_thinking_opens_the_same_as_ids_and_as_text(self):
        svc, off = service(), {"enable_thinking": False}
        ask, force = [{"role": "user", "content": "hi"}], svc.dialect.forced_opening("get_weather")
        ids = svc.prepare(ask, TOOLS, off, 50, force=force)[0]
        svc.engine.takes_text = True
        prompt = svc.prepare(ask, TOOLS, off, 50, force=force)[0]
        self.assertEqual((prompt.ids(), svc.tok.decode(ids)), (ids, prompt.text))
        reply = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Rio"}}}]}
        history = svc.render_text([*ask, reply], TOOLS, {**off, "add_generation_prompt": False})[0]
        self.assertTrue(history.startswith(prompt.text), history)      # the next prompt goes on from this one


if __name__ == "__main__":
    unittest.main()
