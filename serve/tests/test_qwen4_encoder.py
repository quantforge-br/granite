"""The Qwen4 dialect against the model's own reference (encoding_qwen4.py): the prompt of every request in the golden
file is the reference's text, and its ids are the reference's (message text is data there, so a control tag in it is
text); the reply is parsed as the reference parser reads it. Text only: no engine, no pack. The golden file comes from
Basalt's tools/qwen4_golden.py."""
import json
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models.qwen4 import Qwen4, Qwen4Template
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_qwen4_dialect import controls
from serve.util.text import ByteTokenizer

GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures" / "qwen4_golden.json").read_text(encoding="utf-8"))


class Tok(ByteTokenizer):
    """One id per byte, and every control token one id."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                "<|video_pad|>", "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "<think>", "</think>",
                "<tool_call>", "</tool_call>"]


def service(tok=None, script="x"):
    tok = tok or Tok()
    dialect = Qwen4()
    return Service(MockEngine(tok, script, max_context=4096), tok, dialect.template(""), model_name="q4", dialect=dialect)


def reference_ids(tok, segments):
    """What the reference tokenizer does: each segment on its own, control tokens read only where it says so."""
    out = []
    for text, special in segments:
        out += tok.encode(text, parse_special=special)
    return out


class PromptTest(unittest.TestCase):
    def test_every_case_is_the_references_prompt(self):
        svc = service()
        for case in GOLDEN["render"]:
            with self.subTest(case["name"]):
                messages, tools, kwargs = openai_to_messages(case["request"])
                want = "".join(text for text, _ in case["segments"])
                kwargs = svc.thinking_kwargs(kwargs)
                if not case["generation_prompt"]:
                    kwargs = dict(kwargs, add_generation_prompt=False)
                prompt, plain = svc.render_text(messages, tools, kwargs)
                self.assertEqual(prompt, want)
                ids = PromptText(svc.tok, prompt, plain).ids()        # as the engine tokenizes the text
                self.assertEqual(ids, reference_ids(svc.tok, case["segments"]))

    def test_the_cases_cover_what_the_reference_encodes(self):
        names = " ".join(c["name"] for c in GOLDEN["render"])
        for word in ("plain", "system", "reasoning", "tools", "parallel", "effort", "thinking", "image", "video", "control tokens",
                     "ending in a newline", "ending in spaces", "ending in a space"):
            self.assertIn(word, names)


class ReplyIdsTest(unittest.TestCase):
    """The reply is read by token id, as the reference parser reads it: a tag the model writes as ordinary text (prose
    about tool calling) is text; only its control token is the tag."""
    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]
    CALL = [("<tool_call>", True), ("\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n", False),
            ("</tool_call>", True)]

    def read(self, pieces):
        """The reply of `pieces` ((text, as control tokens)) run through the server: (reasoning, content, calls)."""
        svc = service()
        ids = [t for text, control in pieces for t in svc.tok.encode(text, parse_special=control)]
        svc.engine.script = svc.engine.scripts[0] = ids + svc.tok.encode("<|im_end|>", parse_special=True)
        evs = [ev for kind, ev in svc.run(svc.tok.encode("x"), True, self.TOOLS, 1024, {}, threading.Event())
               if kind == "event"]
        return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])

    def test_tags_written_as_text_are_text(self):
        prose = "To call a tool, write <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>."
        self.assertEqual(self.read([("Explaining. </think> is the end.", False), ("</think>", True), (prose, False)]),
                         ("Explaining. </think> is the end.", prose, []))

    def test_control_tokens_are_the_tags(self):
        self.assertEqual(self.read([("hm", False), ("</think>", True), ("Calling.", False)] + self.CALL),
                         ("hm", "Calling.", [("f", {"a": "x"})]))

    def test_a_call_token_mid_line_while_thinking_is_reasoning_text(self):
        self.assertEqual(self.read([("hm ", False)] + self.CALL + [("</think>", True), ("done", False)]),
                         ("hm <tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>", "done", []))

    def test_a_call_token_on_its_own_line_while_thinking_is_a_call(self):
        # the turn ends on the call, and the server does not close the thinking and let the model call again
        self.assertEqual(self.read([("hm\n", False)] + self.CALL), ("hm\n", "", [("f", {"a": "x"})]))

    def test_a_call_written_as_text_while_thinking_stays_thinking(self):
        call = "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(self.read([("hm\n" + call + "\n", False), ("</think>", True), ("done", False)]),
                         ("hm\n" + call + "\n", "done", []))


class ControlsTest(unittest.TestCase):
    def render(self, **kw):
        return Qwen4Template().render([{"role": "user", "content": "x"}], **kw)

    def test_the_effort_the_encoder_names(self):
        for effort in ("xhigh", "high", "low", "off"):
            self.assertIn(f"Reasoning effort is set to {effort}.", self.render(reasoning_effort=effort))

    def test_thinking_off_closes_the_think_block(self):
        self.assertTrue(self.render(enable_thinking=False).endswith("<|im_start|>assistant\n<think></think>"))
        self.assertTrue(self.render(reasoning_effort="off").endswith("<think></think>"))
        self.assertTrue(self.render().endswith("<|im_start|>assistant\n<think>"))

    def test_conflicting_or_unknown_settings_are_request_errors(self):
        for kw in ({"enable_thinking": False, "reasoning_effort": "high"}, {"enable_thinking": True, "reasoning_effort": "off"},
                   {"reasoning_effort": "maximum"}, {"enable_thinking": "no"}, {"preserve_thinking": "no"}):
            with self.subTest(kw), self.assertRaises(TemplateRequestError):
                self.render(**kw)

    def test_a_refused_message_is_a_request_error(self):
        t = Qwen4Template()
        for messages in ([{"role": "wizard", "content": "x"}], [{"role": "user", "content": [{"type": "hologram"}]}]):
            with self.subTest(messages), self.assertRaises(TemplateRequestError):
                t.render(messages)

    def test_the_servers_levels_map_onto_the_encoders(self):
        d = Qwen4()
        self.assertEqual([d.effort_level(x) for x in ("minimal", "low", "medium", "high", "xhigh", "max")],
                         ["low", "low", "high", "high", "xhigh", "xhigh"])


class MarksTest(unittest.TestCase):
    def test_the_dialects_tags_are_marked_by_id(self):
        svc = service()
        self.assertEqual(sorted(svc.marks.values()), sorted(controls(t) for t in ("<think>", "</think>", "<tool_call>", "</tool_call>")))

    def test_a_tokenizer_without_the_control_tokens_is_refused(self):
        tok = ByteTokenizer()
        with self.assertRaises(ValueError):
            Service(MockEngine(tok, "x"), tok, Qwen4Template(), dialect=Qwen4())

    def test_a_forced_opening_is_read_as_the_model_writes_it(self):
        self.assertEqual(service().as_written("<tool_call>\n"), controls("<tool_call>") + "\n")


class ParseTest(unittest.TestCase):
    @staticmethod
    def events(case, cuts=()):
        p = Qwen4().parser(case["thinking"], case["tools"])
        text = controls(case["text"])     # the reference reads every tag in the golden replies as its control token
        events, last = [], 0
        for c in list(cuts) + [len(text)]:
            events += p.feed(text[last:c])
            last = c
        return events + p.finish()

    @classmethod
    def parse(cls, case, cuts=()):
        events = cls.events(case, cuts)
        calls = [{"name": e.call.name, "arguments": e.call.arguments} for e in events if e.kind == "tool_call"]
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"), calls)

    @staticmethod
    def reply(text, thinking=True, **props):
        return {"text": text, "thinking": thinking, "tools": [{"name": "f", "parameters": {"type": "object", "properties": props}}]}

    def test_every_case_is_the_references_reading(self):
        for case in GOLDEN["parse"]:
            ref = case["reference"]
            if "error" in ref:
                continue
            with self.subTest(case["name"]):
                self.assertEqual(self.parse(case), (ref["reasoning_content"] or "", ref["content"] or "", ref["tool_calls"]))

    def test_a_reply_cut_anywhere_reads_the_same(self):
        for case in GOLDEN["parse"]:
            if "error" in case["reference"]:
                continue
            whole = self.parse(case)
            for step in (1, 2, 3, 7):
                with self.subTest(case["name"], step=step):
                    self.assertEqual(self.parse(case, range(step, len(controls(case["text"])), step)), whole)

    def test_streamed_arguments_add_up_to_the_call(self):
        case = next(c for c in GOLDEN["parse"] if c["name"] == "json values")
        for cuts in ((), range(3, len(controls(case["text"])), 5)):
            events = self.events(case, cuts)
            starts = [e.call.id for e in events if e.kind == "tool_start"]
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(starts), len(calls))
            for call in calls:
                streamed = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == call.id)
                self.assertEqual(json.loads(streamed), call.arguments)

    CALL = "<tool_call>\n<function=f>\n<parameter=a>\n{}\n</parameter>\n</function>\n</tool_call>"

    def test_a_declared_string_stays_text(self):
        # the reference reads every value as JSON when it can; the declared type is what tells 75001 the code from 75001 the number
        self.assertEqual(self.parse(self.reply("</think>" + self.CALL.format("75001"), a={"type": "string"}))[2],
                         [{"name": "f", "arguments": {"a": "75001"}}])
        self.assertEqual(self.parse(self.reply("</think>" + self.CALL.format("75001"), a={"type": "integer"}))[2],
                         [{"name": "f", "arguments": {"a": 75001}}])

    def test_text_after_a_call_is_kept(self):
        # the reference drops it
        r, c, calls = self.parse(self.reply("</think>" + self.CALL.format("1") + "\nAnd that is it.", a={}))
        self.assertEqual((c, len(calls)), ("And that is it.", 1))

    def test_a_call_inside_reasoning_is_a_call(self):
        # the thinking goes on after the call up to its </think>, and the answer follows that tag
        case = self.reply("hmm\n" + self.CALL.format("1") + "\nmore</think>done", a={})
        want = ("hmm\nmore", "done", [{"name": "f", "arguments": {"a": 1}}])
        self.assertEqual(self.parse(case), want)
        self.assertEqual(self.parse(case, range(1, len(controls(case["text"])))), want)

    def test_a_call_inside_reasoning_then_its_end(self):
        case = self.reply("hmm\n" + self.CALL.format("1") + "</think>", a={})
        for cuts in ((), range(1, len(controls(case["text"])))):
            self.assertEqual(self.parse(case, cuts), ("hmm\n", "", [{"name": "f", "arguments": {"a": 1}}]))

    def test_a_call_inside_reasoning_reads_back_from_history(self):
        # the turn as parsed goes back in history and the encoder writes it as the template does (the call after the
        # answer): that turn reads as the same reasoning, answer and call
        case = self.reply("hmm\n" + self.CALL.format("1") + "\nmore</think>done", a={})
        r, c, calls = self.parse(case)
        turn = {"role": "assistant", "content": c, "reasoning_content": r,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": x["name"], "arguments": json.dumps(x["arguments"])}} for x in calls]}
        tools = [{"type": "function", "function": t} for t in case["tools"]]
        prompt = Qwen4Template().render([{"role": "user", "content": "x"}, turn], tools, add_generation_prompt=False)
        written = prompt[prompt.rindex("<|im_start|>assistant\n<think>") + len("<|im_start|>assistant\n<think>"):
                         prompt.rindex("<|im_end|>")]
        self.assertEqual(written, "hmm\nmore</think>done" + self.CALL.format("1"))
        self.assertEqual(self.parse(dict(case, text=written)), (r, c, calls))

    def test_a_call_that_does_not_parse_is_text(self):
        r, c, calls = self.parse(self.reply("</think>ok<tool_call>not a call</tool_call>", a={}))
        self.assertEqual((c, calls), ("ok<tool_call>not a call</tool_call>", []))

    def test_a_call_that_streamed_and_does_not_parse_is_not_text_too(self):
        events = self.events(self.reply("</think>ok<tool_call><function=f>\n<parameter=a\n</tool_call>", a={}))
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "ok")
        self.assertEqual("".join(e.text for e in events if e.kind == "tool_args"), "{}")
        self.assertFalse([e for e in events if e.kind == "tool_call"])

    def test_a_value_the_calls_end_cuts_off_streams_without_the_tag(self):
        for kind in ("string", "integer"):
            events = self.events(self.reply("</think><tool_call><function=f>\n<parameter=a>\nabc</tool_call>", a={"type": kind}))
            (call,) = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(call.arguments, {"a": "abc"})
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"a": "abc"}, kind)

    def test_a_reply_that_never_closes_is_kept_as_text(self):
        # the reference raises on a reply missing its </think> or its </tool_call>; the server answers with what came
        self.assertEqual(self.parse(self.reply("still thinking")), ("still thinking", "", []))
        self.assertEqual(self.parse(self.reply("still thinking", thinking=False)), ("", "still thinking", []))


if __name__ == "__main__":
    unittest.main()
