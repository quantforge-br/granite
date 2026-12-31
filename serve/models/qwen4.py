"""The Qwen4 dialect (Qwen4-35B-A3B, architecture `qwen4exp`): prompts from the model's own chat encoder
(serve/models/qwen4_encoding.py), which has no Jinja template, and a reply of compact thinking (`<think>` reasoning
`</think>` answer, nothing between), then `<tool_call>` calls read by their control tokens' ids.
"""
from __future__ import annotations

import json

from serve import frontend
from serve.models.qwen import Qwen
from serve.models.qwen4_encoding import Qwen4ChatEncoder

# the control tokens the model's reference parser splits a reply on, by id; the parser reads them as their marks
MARK = {tag: frontend.LITERAL_TAGS[tag] for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>")}
TAG_OF = {mark: tag for tag, mark in MARK.items()}
# the server's levels as the encoder takes them: it knows xhigh, high and low, so medium is high (its default) and
# minimal is low
EFFORT_LEVELS = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "max": "xhigh", "xhigh": "xhigh"}


class Qwen4Template:
    """Renders messages with Qwen4's encoder, taking the keyword arguments of its Jinja template: `enable_thinking`,
    `reasoning_effort` (xhigh, high, low, off) and `preserve_thinking`. A request the encoder refuses is a 400."""

    source = "qwen4 encoder (serve/models/qwen4_encoding.py)"

    def __init__(self):
        self.encoder = Qwen4ChatEncoder()

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None,
                     reasoning_effort=None, preserve_thinking=True, **_) -> tuple[str, list]:
        """(prompt, plain): the encoder's segments joined, and the character spans of its data segments, where
        control-token text is text."""
        try:
            segments = self.encoder.encode(messages, tools, add_generation_prompt=add_generation_prompt,
                                           enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                                           preserve_thinking=preserve_thinking)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise frontend.TemplateRequestError(str(e)) from None
        texts, plain, at = [], [], 0
        for seg in segments:
            if not seg.text:
                continue
            if not seg.allow_special:
                plain.append((at, at + len(seg.text)))
            texts.append(seg.text)
            at += len(seg.text)
        return "".join(texts), plain


def _as_text(v):
    """`v` (a string, or the JSON of one, or a call's arguments) with each mark back as its tag's text."""
    if isinstance(v, str):
        for mark, tag in TAG_OF.items():
            if mark in v:
                v = v.replace(mark, tag)
            escaped = json.dumps(mark)[1:-1]
            if escaped in v:
                v = v.replace(escaped, tag)
        return v
    if isinstance(v, dict):
        return {_as_text(k): _as_text(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_as_text(x) for x in v]
    return v


def _event_text(e: frontend.Event) -> frontend.Event:
    """The event as the client reads it: a control token the reply holds as text (a `<tool_call>` inside the thinking, a
    call that does not parse) is its tag's text."""
    if e.call is not None:
        e.call.name, e.call.arguments = _as_text(e.call.name), _as_text(e.call.arguments)
    if e.text:
        e.text = _as_text(e.text)
    return e


class Qwen4Parser(frontend.OutputParser):
    """The reply as the model's reference parser reads it, by control token: reasoning ends at the `</think>` token, the
    answer and the text before a call are taken as written, and a call opens at the `<tool_call>` token and ends at the
    next `</tool_call>` token. The same characters written as ordinary text are text (a bare `<function=` too). Fed the
    Detokenizer's marks for those tokens (Qwen4.marked_controls).

    A call token the model writes inside its thinking, at the start of a line and outside code, is a call too: the
    thinking it goes on with up to its `</think>` token is reasoning, and the answer after that token is the answer."""
    trim_newlines = False
    call_in_reasoning = True
    by_id = True
    allow_calls = True
    think_close, call_open, call_close = MARK["</think>"], MARK["<tool_call>"], MARK["</tool_call>"]

    def feed(self, delta: str, *, final: bool = False) -> list[frontend.Event]:
        if not self.allow_calls:    # the opener is ordinary text in both the reasoning and the answer
            delta = delta.replace(self.call_open, frontend.CALL_START)
        return [_event_text(e) for e in super().feed(delta, final=final)]

    def finish(self) -> list[frontend.Event]:
        return [_event_text(e) for e in super().finish()]


class Qwen4(Qwen):
    """Qwen4 (`Qwen4-35B-A3B`): Qwen3.5's tool calls, thinking written compactly, the effort in the system turn (xhigh,
    high, low or off) and the tool results in their own role."""
    name = "qwen4"
    reasoning_close = "</think>"
    effort_turn = ""
    call_newlines = 0                   # the encoder writes a call right after the thinking's close or the answer
    minimal_effort = True               # minimal is the encoder's low, not thinking off
    marked_controls = MARK
    states_schema_with_tools = False    # told the schema, it calls tools a question does not need

    def template(self, source):
        return Qwen4Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Qwen4Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def parser_for_request(self, thinking, tools, tool_choice):
        parser = self.parser(thinking, tools)
        parser.allow_calls = frontend.tool_choice_of(tool_choice)[0] != "none"
        return parser

    def video_text(self, times, rows):
        # Qwen4's processor replaces only the marker's pad, so the template's own start and end stay around the groups
        return "<|vision_start|>" + super().video_text(times, rows) + "<|vision_end|>"

    def forced_opening(self, name):
        # any tool: only the call's opening, so the model writes `<function=` and the name as it tokenizes them
        return frontend.CALL_START + "\n" if name is None else super().forced_opening(name)

    def effort_level(self, level):
        """The frontend's level as the encoder takes it (EFFORT_LEVELS); a number is refused."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return EFFORT_LEVELS.get(level, level)
