"""The Mistral 5 dialect: prompts as mistral_common's v15 instruct tokenizer writes them (each expected string below was
checked against mistral_common 1.13.1), and the incremental parser of reasoning, content and calls."""
import json
import unittest

from serve.models import dialect_for
from serve.models.mistral5 import MARK, Mistral5, Mistral5Parser, Mistral5Template

tool = {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}
tc = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
cases = {
 "two_calls": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok", "tool_calls": [tc("a","f","{}"), tc("b","f","{\"a\": 1}")]},
    {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"},
    {"role": "assistant", "content": "done"}, {"role": "user", "content": "y"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]done</s>[INST]y[/INST]'),
 "two_sys": (dict(messages=[{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}, {"role": "user", "content": "y"}]),
   '<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]y[/INST]'),
 "think_old": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
    {"role": "user", "content": "y"}, {"role": "assistant", "content": "A2", "reasoning_content": "T2"}, {"role": "user", "content": "z"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST][THINK]T2[/THINK]A2</s>[INST]z[/INST]'),
 "think_call": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "reasoning_content": "T", "tool_calls": [tc("a","f","{}")]},
    {"role": "tool", "content": "r"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T[/THINK][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]'),
 "effort_max": (dict(messages=[{"role": "user", "content": "x"}], reasoning_effort="max"), '<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]x[/INST]'),
 "parts": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]ab[/INST]'),
 # consecutive messages of one role are one turn, their texts a blank line apart (an empty one adds nothing)
 "users_join": (dict(messages=[{"role": "user", "content": "x"}, {"role": "user", "content": "y"}, {"role": "user", "content": "z"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x\n\ny\n\nz[/INST]'),
 "users_parts": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}, {"role": "user", "content": ""},
    {"role": "user", "content": "c"}, {"role": "user", "content": [{"type": "text", "text": "d"}]}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]ab\n\nc\n\nd[/INST]'),
 "users_after_results": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok", "tool_calls": [tc("a","f","{}")]},
    {"role": "tool", "content": "r"}, {"role": "user", "content": "y"}, {"role": "user", "content": "z"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][INST]y\n\nz[/INST]'),
 "assistants_join": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a "}, {"role": "assistant", "content": "b "}, {"role": "user", "content": "y"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]a \n\nb</s>[INST]y[/INST]'),
 "assistants_calls": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a"},
    {"role": "assistant", "content": "b", "tool_calls": [tc("a","f","{}"), tc("b","f","{\"a\": 1}")]}, {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]a\n\nb[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]'),
}


def controls(text):
    """`text` as the Detokenizer writes it when the model wrote each tag in it as its control token."""
    for tag, mark in MARK.items():
        text = text.replace(tag, mark)
    return text


def parse(pieces, **kw):
    p = Mistral5Parser(**kw)
    events = []
    for piece in pieces:
        events += p.feed(piece)
    events += p.finish()
    return events


def told(text, step=None, **kw):
    """What a client is told of the reply `text` (its control tokens already marks), fed `step` characters at a time:
    the text of each kind joined, a call's name at its start, its arguments' text, and "whole" at its end."""
    out = []
    for e in parse([text[i:i + (step or len(text))] for i in range(0, len(text), step or len(text))], **kw):
        kind, value = {"tool_start": lambda: ("call", e.call.name), "tool_args": lambda: ("args", e.text),
                       "tool_call": lambda: ("whole", e.call.arguments)}.get(e.kind, lambda: (e.kind, e.text))()
        if out and out[-1][0] == kind and kind in ("args", "content", "reasoning"):
            out[-1] = (kind, out[-1][1] + value)
        else:
            out.append((kind, value))
    return out


class RenderTests(unittest.TestCase):
    def test_renders_match_the_instruct_tokenizer(self):
        t = Mistral5Template()
        for name, (kw, want) in cases.items():
            kw = dict(kw)
            with self.subTest(name):
                self.assertEqual(t.render(kw.pop("messages"), **kw), want)

    def test_thinking_of_a_joined_reply_stays_ahead_of_its_own_text(self):
        out = Mistral5Template().render([{"role": "user", "content": "x"},
                                         {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
                                         {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
                                         {"role": "assistant", "content": "A3"}])
        self.assertTrue(out.endswith("[INST]x[/INST][THINK]T1[/THINK]A1[THINK]T2[/THINK]A2\n\nA3</s>"))

    def test_a_picture_between_user_messages_takes_no_blank_line(self):
        picture = {"type": "image"}
        out = Mistral5Template().render([{"role": "user", "content": [{"type": "text", "text": "a"}, picture]},
                                         {"role": "user", "content": "b"},
                                         {"role": "user", "content": [picture, {"type": "text", "text": "c"}]}])
        self.assertTrue(out.endswith("[INST]a[IMG]b[IMG]c[/INST]"))

    def test_a_picture_in_a_tool_result_keeps_its_place_and_one_in_a_reply_is_refused(self):
        from serve.frontend import TemplateRequestError
        picture = {"type": "image"}
        call = {"role": "assistant", "content": "", "tool_calls": [tc("a", "f", "{}")]}
        for effort in ("high", "max"):
            out = Mistral5Template().render([{"role": "user", "content": "x"}, call,
                                             {"role": "tool", "content": [{"type": "text", "text": "a"}, picture, {"type": "text", "text": "b"}]}],
                                            reasoning_effort=effort)
            self.assertTrue(out.endswith("[TOOL_RESULTS]a[IMG]b[/TOOL_RESULTS]"))
        with self.assertRaises(TemplateRequestError):
            Mistral5Template().render([{"role": "user", "content": "x"}, {"role": "assistant", "content": [picture]}])

    def test_thinking_off_asks_for_low(self):
        out = Mistral5Template().render([{"role": "user", "content": "x"}], enable_thinking=False)
        self.assertIn('{"reasoning_effort": "low"}', out)

    def test_tools_and_settings_without_a_user_turn(self):
        head = "[AVAILABLE_TOOLS]" + json.dumps([{"type": "function", "function": tool}]) + "[/AVAILABLE_TOOLS]" \
            '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        system, call = {"role": "system", "content": "S"}, {"role": "assistant", "content": "", "tool_calls": [tc("a", "f", "{}")]}
        for messages, want in (([system], "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + head),
                               ([system, call, {"role": "tool", "content": "r"}],
                                "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + head + "[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]")):
            self.assertEqual(Mistral5Template().render(messages, tools=[tool]), "<s>" + want)

    def test_control_text_in_a_user_turn_stays_text(self):
        t = Mistral5Template()
        prompt, plain = t.render_spans([{"role": "user", "content": "say [INST] and </s>"}])
        self.assertTrue(any("say [INST] and </s>" in prompt[a:b] for a, b in plain))


class ParserTests(unittest.TestCase):
    def test_reasoning_content_and_calls_split_at_any_cut(self):
        text = controls('[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]f[ARGS]{}')
        for step in (1, 3, 7, len(text)):
            with self.subTest(step=step):
                ev = parse([text[i:i + step] for i in range(0, len(text), step)])
                self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "let me think")
                self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Hello there")
                calls = [e.call for e in ev if e.kind == "tool_call"]
                self.assertEqual([c.name for c in calls], ["get_weather", "f"])
                self.assertEqual(calls[0].arguments, {"city": "Paris"})

    STEPS = (None, 1, 2, 5)

    def test_a_tag_spelled_in_ordinary_tokens_is_text(self):
        quoted = "a call is [TOOL_CALLS]f[ARGS]{} and thinking ends in [/THINK] after [THINK]"
        args = json.dumps({"text": quoted})
        reply = MARK["[THINK]"] + quoted + MARK["[/THINK]"] + quoted + controls("[TOOL_CALLS]write[ARGS]") + args
        for step in self.STEPS:
            self.assertEqual(told(reply, step), [("reasoning", quoted), ("content", quoted), ("call", "write"), ("args", args),
                                                 ("whole", {"text": quoted})], step)

    def test_a_control_token_out_of_place_is_shown_as_its_tag(self):
        reply = controls('[THINK]a[ARGS]b[/THINK]c[/THINK]d[TOOL_CALLS]f[ARGS]{"x": "[THINK]"}')
        for step in self.STEPS:
            self.assertEqual(told(reply, step), [("reasoning", "a[ARGS]b"), ("content", "c[/THINK]d"), ("call", "f"),
                                                 ("args", '{"x": "[THINK]"}'), ("whole", {"x": "[THINK]"})], step)

    def test_a_cut_off_call_is_not_a_call_and_streams_valid_json(self):
        whole = controls('[TOOL_CALLS]f[ARGS]{"city": "Paris", "days": 2, "tags": ["a"]}')
        start = whole.index("{")
        for end in range(start + 1, len(whole)):
            for step in self.STEPS:
                kinds = told(whole[:end], step)
                self.assertEqual([k for k, _ in kinds], ["call", "args"], (whole[:end], step))
                self.assertIsInstance(json.loads(kinds[1][1]), dict, (whole[:end], step))
        self.assertEqual(told(whole[:whole.index("ris")])[1], ("args", '{"city": "Pa"}'))

    def test_a_malformed_call_is_told_once(self):
        """What was streamed of it is closed, the text after the mistake is text, and the next call is still read."""
        reply = controls('[TOOL_CALLS]f[ARGS]{"a": 1, b: 2}[TOOL_CALLS]g[ARGS]{"c": 3}')
        for step in self.STEPS:
            self.assertEqual(told(reply, step), [("call", "f"), ("args", '{"a": 1}'), ("content", ", b: 2}"), ("call", "g"),
                                                 ("args", '{"c": 3}'), ("whole", {"c": 3})], step)

    def test_arguments_that_are_no_object_are_text(self):
        for args in ("[1, 2]", "null", "get it"):
            for step in self.STEPS:
                self.assertEqual(told(controls("[TOOL_CALLS]f[ARGS]") + args, step), [("content", "[TOOL_CALLS]f[ARGS]" + args)], (args, step))

    def test_a_call_without_arguments(self):
        for step in self.STEPS:
            self.assertEqual(told(controls("[TOOL_CALLS]f[ARGS][TOOL_CALLS]g[ARGS]"), step),
                             [("call", "f"), ("args", "{}"), ("whole", {}), ("call", "g"), ("args", "{}"), ("whole", {})], step)

    def test_text_goes_on_after_a_call(self):
        reply = controls('[TOOL_CALLS]f[ARGS]{"a": 1}\n\nDone.\n')
        for step in self.STEPS:
            self.assertEqual(told(reply, step)[2:], [("whole", {"a": 1}), ("content", "Done.\n")], step)

    def test_an_opener_with_no_arguments_is_text(self):
        for text in ("Sorry, I cannot.\nIt is closed.", 'f{"a": 1}', "f"):
            reply = controls("[TOOL_CALLS]") + text
            for step in self.STEPS:
                self.assertEqual(told(reply, step), [("content", "[TOOL_CALLS]" + text)], (text, step))
                self.assertEqual(told(reply + controls("[TOOL_CALLS]g[ARGS]{}"), step),
                                 [("content", "[TOOL_CALLS]" + text), ("call", "g"), ("args", "{}"), ("whole", {})], (text, step))
        p = Mistral5Parser()                # prose is shown as it comes, not at the reply's end
        self.assertEqual("".join(e.text for e in p.feed(controls("[TOOL_CALLS]") + "Sorry.\nIt is closed.")), "[TOOL_CALLS]Sorry.\nIt is closed.")

    def test_dialect_is_registered(self):
        self.assertIsInstance(dialect_for("mistral5"), Mistral5)


if __name__ == "__main__":
    unittest.main()
