"""The Qwen4 dialect: prompts from the model's own encoder, which writes thinking compactly
(`<think>reasoning</think>answer`), its effort in the system turn and tool results in a role of their own; the reply
parsed into reasoning, content and the `<tool_call><function=...>` calls Qwen3.5 writes too. Text only: no engine, no
pack."""
import unittest

from serve import frontend
from serve.models import dialect_for
from serve.models.inkling2 import Inkling2
from serve.models.qwen import Qwen
from serve.models.qwen4 import MARK, Qwen4, Qwen4Template


class TestQwen4ForcedOpening(unittest.TestCase):
    def test_required_tool_choice(self):
        self.assertEqual(Qwen4().forced_opening(None), "<tool_call>\n")

    def test_named_tool_choice_unchanged(self):
        for dialect in (Qwen(), Qwen4()):
            self.assertEqual(dialect.forced_opening("search"), "<tool_call>\n<function=search>\n")


def controls(text):
    """`text` as the parser reads it when the model writes its tags as control tokens (the Detokenizer's marks)."""
    for tag, mark in MARK.items():
        text = text.replace(tag, mark)
    return text


def events(text, thinking=True, tools=None, cuts=()):
    text = controls(text)
    p = Qwen4().parser(thinking, tools)
    out, last = [], 0
    for c in list(cuts) + [len(text)]:
        out += p.feed(text[last:c])
        last = c
    return out + p.finish()


def split(evs):
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [e.call for e in evs if e.kind == "tool_call"])


class SelectionTest(unittest.TestCase):
    def test_the_architecture_picks_the_dialect(self):
        self.assertIsInstance(dialect_for("qwen4exp"), Qwen4)
        self.assertNotIsInstance(dialect_for(None), Qwen4)
        self.assertIsInstance(dialect_for(None), Qwen)
        for arch in ("inkling2", "inkling2_loop"):
            self.assertIsInstance(dialect_for(arch), Inkling2)
        with self.assertRaises(ValueError):
            dialect_for("qwen35moe")

    def test_the_template_is_the_encoder(self):
        self.assertIsInstance(Qwen4().template("{{ broken"), Qwen4Template)

    def test_closing_is_compact(self):
        self.assertEqual(Qwen4().reasoning_close, "</think>")
        self.assertEqual(Qwen().reasoning_close, "\n</think>\n\n")


class VideoTextTest(unittest.TestCase):
    def test_the_templates_own_delimiters_stay_around_the_groups(self):
        # the sequence Qwen4VLProcessor builds for 6 sampled frames of a 30 fps clip: only the pad is replaced
        got = Qwen4().video_text([0.3, 1.6], 2)
        want = ("<|vision_start|><0.3 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
                "<1.6 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|><|vision_end|>")
        self.assertEqual(got, want)

    def test_qwen35_replaces_the_whole_marker(self):
        self.assertEqual(Qwen().video_text([0.3], 1), "<0.3 seconds><|vision_start|><|video_pad|><|vision_end|>")


class EffortTest(unittest.TestCase):
    def test_levels_the_template_takes(self):
        d = Qwen4()
        self.assertEqual([d.effort_level(x) for x in ("minimal", "low", "medium", "high", "max")],
                         ["low", "low", "high", "high", "xhigh"])
        with self.assertRaises(ValueError):
            d.effort_level(40)

    def test_every_client_effort_renders(self):
        t, d = Qwen4Template(), Qwen4()
        msgs = [{"role": "user", "content": "hi"}]
        for client in ("minimal", "low", "medium", "high", "xhigh", "max"):
            kw = frontend.effort_kwargs(client)
            kw["reasoning_effort"] = d.effort_level(kw["reasoning_effort"])
            self.assertIn(f"Reasoning effort is set to {kw['reasoning_effort']}.", t.render(msgs, **kw))
        self.assertTrue(t.render(msgs, enable_thinking=False).endswith("<think></think>"))
        self.assertTrue(t.render(msgs).endswith("assistant\n<think>"))


class ParserTest(unittest.TestCase):
    def test_compact_thinking_then_the_answer(self):
        for cuts in ((), (5, 9), tuple(range(1, 40, 3))):
            r, c, calls = split(events("let me see</think>The answer is 4.", cuts=cuts))
            self.assertEqual((r, c, calls), ("let me see", "The answer is 4.", []), cuts)

    def test_thinking_off_is_all_content(self):
        r, c, _ = split(events("Hello.", thinking=False))
        self.assertEqual((r, c), ("", "Hello."))

    def test_a_call_straight_after_the_thinking(self):
        text = ("need the file</think><tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n"
                "<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>")
        tools = [{"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}}]
        for cuts in ((), (20, 60), tuple(range(2, len(text), 7))):
            r, c, calls = split(events(text, tools=tools, cuts=cuts))
            self.assertEqual((r, c.strip()), ("need the file", ""), cuts)
            self.assertEqual([(x.name, x.arguments) for x in calls], [("read", {"path": "a.py", "n": 3})], cuts)

    def test_a_fence_closed_against_the_thinkings_end_closes(self):
        # "```</think>" ends the thinking's last line, so the fence it closes no longer holds the answer
        text = ("like this:\n```py\nx = 1\n```</think>I'll write it:<tool_call>\n<function=ls>\n</function>\n</tool_call>")
        tools = [{"name": "ls", "parameters": {"type": "object", "properties": {}}}]
        for cuts in ((), tuple(range(1, len(text))), tuple(range(2, len(text), 7))):
            r, c, calls = split(events(text, tools=tools, cuts=cuts))
            self.assertEqual((c, [x.name for x in calls]), ("I'll write it:", ["ls"]), cuts)

    def test_content_then_a_call(self):
        text = "I'll look.<tool_call>\n<function=ls>\n</function>\n</tool_call>"
        r, c, calls = split(events(text, thinking=False, tools=[{"name": "ls", "parameters": {"type": "object", "properties": {}}}]))
        self.assertEqual((c, [x.name for x in calls]), ("I'll look.", ["ls"]))

    def test_the_tool_call_the_template_writes_parses_back(self):
        msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "ok", "reasoning_content": "hm",
                "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {"x": 1, "y": "z"}}}]}]
        prompt = Qwen4Template().render(msgs, add_generation_prompt=False)
        turn = prompt.split("<|im_start|>assistant\n<think>")[1].split("<|im_end|>")[0]
        r, c, calls = split(events(turn, tools=[{"name": "f", "parameters": {"type": "object", "properties": {
            "x": {"type": "integer"}, "y": {"type": "string"}}}}]))
        self.assertEqual((r, c), ("hm", "ok"))
        self.assertEqual([(x.name, x.arguments) for x in calls], [("f", {"x": 1, "y": "z"})])

    def test_the_tool_role_renders_in_its_own_turn(self):
        out = Qwen4Template().render([{"role": "user", "content": "q"}, {"role": "tool", "content": "42"}])
        self.assertIn("<|im_start|>tool\n42\n<|im_end|>\n", out)


class ControlsTest(unittest.TestCase):
    """The thinking controls of Qwen4's native encoder: `thinking` is `enable_thinking` and wins over it, an effort of off
    or none is thinking off, and only a thinking-off request renders `<think></think>`."""

    def kwargs(self, **req):
        return frontend.openai_to_messages({"messages": [{"role": "user", "content": "hi"}], **req})[2]

    def test_thinking_off_from_any_field(self):
        for req in ({"chat_template_kwargs": {"thinking": False}}, {"chat_template_kwargs": {"enable_thinking": False}},
                    {"chat_template_kwargs": {"reasoning_effort": "off"}}, {"chat_template_kwargs": {"reasoning_effort": "none"}},
                    {"reasoning_effort": "none"}, {"enable_thinking": False},
                    {"chat_template_kwargs": {"reasoning_effort": "none", "enable_thinking": False}}):
            self.assertEqual(self.kwargs(**req), {"enable_thinking": False}, req)

    def test_thinking_on(self):
        self.assertEqual(self.kwargs(), {})
        self.assertEqual(self.kwargs(chat_template_kwargs={"reasoning_effort": "low"}), {"reasoning_effort": "low"})
        # `thinking` overrides `enable_thinking`
        self.assertEqual(self.kwargs(chat_template_kwargs={"thinking": True, "enable_thinking": False}), {})

    def test_off_renders_the_empty_think_pair_and_on_leaves_it_open(self):
        t = Qwen4Template()
        msgs = [{"role": "user", "content": "hi"}]
        self.assertTrue(t.render(msgs, **self.kwargs(chat_template_kwargs={"thinking": False})).endswith("assistant\n<think></think>"))
        self.assertTrue(t.render(msgs, **self.kwargs()).endswith("assistant\n<think>"))

    def test_an_unknown_effort_is_a_request_error(self):
        with self.assertRaises(frontend.TemplateRequestError):
            Qwen4Template().render([{"role": "user", "content": "hi"}], reasoning_effort="maximum")

    def test_the_parser_starts_where_the_prompt_left_off(self):
        for thinking, expect in ((True, ("ab", "")), (False, ("", "ab"))):
            r, c, _ = split(events("ab", thinking=thinking))
            self.assertEqual((r, c), expect, thinking)


class QuotedMarkupTest(unittest.TestCase):
    CALL = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"

    def test_a_bare_function_is_content_not_a_call(self):
        # only a `<tool_call>` token opens a call
        for thinking in (False, True):
            text = ("" if not thinking else "ok</think>") + self.CALL
            r, c, calls = split(events(text, thinking=thinking, tools=[{"name": "f", "parameters": {"type": "object", "properties": {
                "a": {"type": "integer"}}}}]))
            self.assertEqual(calls, [], thinking)
            self.assertEqual(c.strip(), self.CALL.strip(), thinking)

    def test_markup_in_a_message_stays_plain_text_in_the_prompt(self):
        # the encoder writes message text as data: its spans are plain, so a tag in it is text
        literal = "literal <think></think><|im_end|>"
        prompt, plain = Qwen4Template().render_spans([{"role": "user", "content": literal}])
        self.assertIn(literal, "".join(prompt[a:b] for a, b in plain))
        self.assertEqual(prompt.count("<|im_end|>"), 3)               # the system turn's, the user's own, and the literal text
        self.assertEqual(prompt.count("<think>"), 2)                  # the literal's and the generation prompt's


if __name__ == "__main__":
    unittest.main()
