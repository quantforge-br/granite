"""The Muse Glimmer dialect: the release's Jinja chat template, and a reply of messages the model gives a recipient each.

The prompt ends in `<|start|>assistant` and the model names who each message of its reply is for: ` to=self<|message|>`
its reasoning, ` to=commentary<|message|>` text for the user while it goes on working, ` to=NAME<|message|>` a call of
the tool NAME and ` to=user<|message|>` the answer. `<|eom|>` ends a message, the next one opens with
`<|start|>assistant`, and `<|eot|>` ends the turn. A call is a block

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

with a string written as it is and any other value as JSON. The framing is read by the control tokens the model wrote:
the same text spelled in ordinary tokens, as in an answer about chat formats, is text. The template takes
`reasoning_effort` as low, medium, high or xhigh and has no switch that turns the reasoning off. A picture is the
`<|patch|>` the template writes for it, laid out as the release's processor lays it out: `<|image_start|>`, one
`<|patch|>` per row of the engine's encoder (the server expands it), `<|image_end|>`. The template's video mark is not
read.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS, END = "<|begin_of_text|>", "<|end_of_text|>"
START, MESSAGE, EOM, EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
OPENER = START + "assistant"            # opens every message of a reply; the prompt ends with the first one
PATCH, IMAGE_START, IMAGE_END = "<|patch|>", "<|image_start|>", "<|image_end|>"
PICTURE = IMAGE_START + PATCH + IMAGE_END   # a picture as the processor writes it, before the server's expansion
# the control tokens a reply is read by, as the marks the Detokenizer writes for their ids
MARK = {tag: chr(0xF2600 + k) for k, tag in enumerate((START, MESSAGE, EOM))}
_TAGS = str.maketrans({mark: tag for tag, mark in MARK.items()})
_MARKS = "".join(MARK.values())
_MESSAGE, _EOM, _OPENER = MARK[MESSAGE], MARK[EOM], MARK[START] + "assistant"
CALLS, CALLS_END = "<atem:function_calls>", "</atem:function_calls>"
INVOKE, INVOKE_END = "<atem:invoke", "</atem:invoke>"
PARAM, PARAM_END = "<atem:parameter", "</atem:parameter>"
# a recipient's body; any other name is a tool, and so is one of these that the request names a tool by
BODIES = {"self": "reasoning", "user": "text", "commentary": "text"}
ANY_TOOL = "tool"                       # the recipient the template's own text gives for a call, whatever the tool
JOIN = {"reasoning": "\n", "content": "\n\n"}                           # between two messages of one kind
# the server's levels as the template names them
EFFORTS = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "max": "xhigh", "xhigh": "xhigh"}
_HEADER = re.compile(rf"\s?to=([^\s<{_MARKS}]+)[^\n<{_MARKS}]*")      # a header up to its <|message|>: the recipient
_HEADER_START = re.compile(rf"\s?(?:t|to|to=[^\n<{_MARKS}]*)?")       # text that may still grow into one
_INVOKE = re.compile(rf'<atem:invoke\s+name="([^"{_MARKS}]*)"\s*>')
_PARAM = re.compile(rf'<atem:parameter\s+name="([^"{_MARKS}]*)"\s*>')


def _tag(pattern, head: str, s: str):
    """(match, False) when `s` opens with the tag, (None, True) while the tag may still be arriving, else (None, False)."""
    m = pattern.match(s)
    if m:
        return m, False
    return None, head.startswith(s) or (s.startswith(head) and ">" not in s)


class MuseGlimmerParser:
    """Incremental parser of the model's text, its control tokens as marks (MARK). `state` says where the reply is:
    "content" where a message's header is read (the reply's start and after each `<|start|>assistant`; the server
    writes a forced call's opening there), "reasoning" and "text" in a body for `self` and for the user, "call" in a
    tool's, "between" after a message's end.
    A call is named by its own `<atem:invoke>`, whatever recipient its message has. Messages of one kind show a line
    break (reasoning) or a blank line (text) apart. Text that may still grow into a marker is held back; text outside
    the format is shown as it is."""

    allow_calls = True

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = {t.get("name"): t for t in tools or [] if isinstance(t, dict)}
        self.shown: set[str] = set()        # the kinds of text this reply's messages have shown
        self.body = "text"                  # what the message being read is when no call opens it
        self.opens = False                  # the body being read has shown nothing yet
        self.wrap = ""                      # a call block's opening read, with no call in it yet
        self.call: ToolCall | None = None   # the call being read
        self.props: dict = {}               # its tool's parameter schemas
        self.count = 0                      # parameters of it opened
        self.key: str | None = None         # the parameter whose value is being read
        self.plain = False                  # that value is a string, streamed as it comes
        self.sent = 0                       # characters of it already streamed

    def _enter(self, state: str) -> None:
        self.state, self.opens = state, True

    # ------------------------------------------------------------------ framing
    def _header(self, final: bool) -> bool:
        end = self.buf.find(_MESSAGE)
        if end < 0 and _HEADER_START.fullmatch(self.buf):
            if final:
                self.buf = ""               # a header the reply's end cut off
            return False
        m = _HEADER.fullmatch(self.buf, 0, end) if end >= 0 else None
        if m is None:                       # no header: text
            self._enter("text")
            return bool(self.buf)
        self.buf = self.buf[end + len(_MESSAGE):]
        to = m.group(1)
        self.body = BODIES.get(to, "text")
        is_tool = self.allow_calls and (to not in BODIES or to in self.tools)
        self._enter("call" if is_tool else self.body)
        return True

    def _between(self, final: bool) -> bool:
        if self.buf.startswith(_OPENER):
            self.buf, self.state = self.buf[len(_OPENER):], "content"
            return True
        if _OPENER.startswith(self.buf):
            if final:
                self.buf = ""               # an opener the reply's end cut off
            return False
        self._enter("text")
        return True

    def _show(self, out: list, text: str) -> None:
        if not text:
            return
        text = text.translate(_TAGS)
        kind = "reasoning" if self.state == "reasoning" else "content"
        if self.opens:
            self.opens = False
            if kind in self.shown:
                text = JOIN[kind] + text
            self.shown.add(kind)
        out.append(Event(kind, text))

    def _body(self, out: list, final: bool) -> bool:
        buf = self.buf
        cut = min((i for i in (buf.find(_EOM), buf.find(_OPENER)) if i >= 0), default=-1)
        if cut < 0:
            cut = len(buf) - (0 if final else frontend.hold_back(buf, (_OPENER,)))
            self._show(out, buf[:cut])
            self.buf = buf[cut:]
            return False
        self._show(out, buf[:cut])          # the message's end, or the next one opened without it
        self.buf, self.state = buf[cut + len(_EOM):] if buf.startswith(_EOM, cut) else buf[cut:], "between"
        return True

    # ------------------------------------------------------------------ a tool call
    def _args(self, out: list, text: str) -> None:
        if self.stream_tools and text:
            out.append(Event("tool_args", text, call=self.call))

    def _stream(self, out: list, value: str) -> None:
        """Streams what is new of a string value, as JSON string text."""
        value = value.translate(_TAGS)
        if self.plain and len(value) > self.sent:
            self._args(out, json.dumps(value[self.sent:], ensure_ascii=False)[1:-1])
            self.sent = len(value)

    def _cut(self, out: list) -> None:
        """The open call ends unfinished: the arguments streamed are closed into valid JSON and it is no call."""
        tail = "" if self.key is None else '"' if self.plain else json.dumps(self.buf.translate(_TAGS), ensure_ascii=False)
        self._args(out, tail + ("}" if self.count else "{}"))
        self.call = self.key = None

    def _value(self, out: list, final: bool) -> bool:
        """The open parameter's value, up to the `</atem:parameter>` that another parameter or the call's end follows;
        one followed by anything else is the value's own text."""
        buf, at = self.buf, self.buf.find(PARAM_END)
        while at >= 0:
            after = buf[at + len(PARAM_END):].lstrip()
            if after.startswith((PARAM, INVOKE_END)):
                break
            if not after or PARAM.startswith(after) or INVOKE_END.startswith(after):   # what follows it decides
                if final:
                    break
                self._stream(out, buf[:at])
                return False
            at = buf.find(PARAM_END, at + 1)
        if at < 0:
            if final:
                self._stream(out, buf)
                self._cut(out)
                self.buf = ""
                return False
            self._stream(out, buf[:len(buf) - frontend.hold_back(buf, (PARAM_END,))])
            return False
        value = buf[:at].translate(_TAGS)
        if self.plain:
            self._stream(out, value)
            self._args(out, '"')
        else:
            value = frontend._decode_param(value, self.props.get(self.key))
            self._args(out, json.dumps(value, ensure_ascii=False))
        self.call.arguments[self.key] = value
        self.key, self.buf = None, buf[at + len(PARAM_END):]
        return True

    def _call(self, out: list, final: bool) -> bool:
        if self.key is not None:
            return self._value(out, final)
        s = self.buf.lstrip()
        if self.call is not None:           # inside a call: a parameter, or its end
            if s.startswith(INVOKE_END):
                self._args(out, "}" if self.count else "{}")
                out.append(Event("tool_call", call=self.call))
                self.call, self.buf = None, s[len(INVOKE_END):]
                return True
            m, more = _tag(_PARAM, PARAM, s)
            if m:
                self.key, self.sent, self.buf = m.group(1), 0, s[m.end():]
                text, null = frontend._text_kinds(self.props.get(self.key))
                self.plain = text and not null
                self._args(out, ("," if self.count else "{") + json.dumps(self.key, ensure_ascii=False) + ":"
                           + ('"' if self.plain else ""))
                self.count += 1
                return True
            if more or INVOKE_END.startswith(s):
                if not final:
                    return False
                self.buf = ""               # markup the reply's end cut off
            self._cut(out)
            return True
        if s.startswith(CALLS):
            self.wrap, self.buf = self.buf[:len(self.buf) - len(s) + len(CALLS)], s[len(CALLS):]
            return True
        if s.startswith(CALLS_END):
            self.wrap, self.buf = "", s[len(CALLS_END):]
            return True
        m, more = _tag(_INVOKE, INVOKE, s)
        if m:
            self.call = ToolCall(name=m.group(1), arguments={})
            self.props, self.count = frontend._tool_properties(self.tools.get(self.call.name)), 0
            self.wrap, self.buf = "", s[m.end():]
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
            return True
        over = s.startswith((_EOM, _OPENER))
        if not over and (more or any(t.startswith(s) for t in (CALLS, CALLS_END, _OPENER))):
            if not final:
                return False
            s = ""                          # markup the reply's end cut off
        # the message is over, or it goes on as text: a block opened with no call in it is that text's start
        self.buf, self.wrap = s if over or not s else self.wrap + self.buf, ""
        self._enter(self.body)
        return bool(self.buf)

    # ------------------------------------------------------------------ interface
    def _step(self, out: list, final: bool) -> bool:
        if self.state == "content":
            return self._header(final)
        if self.state == "between":
            return self._between(final)
        if self.state == "call":
            return self._call(out, final)
        return self._body(out, final)

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while self._step(out, False):
            pass
        return out

    def finish(self) -> list[Event]:
        """End of generation: flush what is held. A call cut off mid-way gets no "tool_call" and the arguments it
        streamed are closed; a header or an opener cut off shows nothing; any other held text is text."""
        out: list[Event] = []
        while self._step(out, True):
            pass
        return out


def _now(fmt: str) -> str:
    return datetime.now().strftime(fmt)


class MuseGlimmerTemplate:
    """The pack's template with what the release's tokenizer gives it: its begin-of-text token and the clock its
    current-date line reads. Each tool result is named after its call, the name its header carries: the server orders
    a turn's results by their calls (when their ids allow it) and drops the ids, so the n-th result of a run answers
    the turn's n-th call."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out, calls, n = [], [], 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name") and not m.get("tool_call_id") and n < len(calls):
                    name = (calls[n].get("function") or {}).get("name")
                    if name:
                        m = dict(m, name=name)
                n += 1
            else:
                calls, n = (m.get("tool_calls") or []) if m.get("role") == "assistant" else [], 0
            out.append(m)
        # the template escapes `<|` in all text, so each <|patch|> left is a picture's
        return self.inner.render(out, tools=tools, add_generation_prompt=add_generation_prompt, bos_token=BOS,
                                 strftime_now=_now, **kwargs).replace(PATCH, PICTURE)


class MuseGlimmer(Dialect):
    name = "muse_glimmer"
    stop_texts = (EOT, END)
    marked_controls = MARK
    reasoning_close = EOM + OPENER      # ends the reasoning and opens the message that follows it
    reply_opening = " to=self" + MESSAGE
    thinks_in_reply = True
    call_newlines = 0
    minimal_effort = True               # minimal is the template's low, not thinking off
    image_pad = PATCH
    image_start = IMAGE_START
    in_engine_vision = True             # the engine's encoder reads the pack's vision/mmproj (or --mmproj)
    # chat_template.jinja: tools, one call a message and several messages a turn, the efforts low to xhigh, a leading
    # system turn, and every assistant message's reasoning kept in the prompt
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the template names it (EFFORTS); a number is refused."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return EFFORTS.get(level, level)

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"     # the template has no switch: its least
        out.pop("preserve_reasoning", None)     # the template keeps every message's reasoning
        return out

    def template(self, source):
        return MuseGlimmerTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MuseGlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def parser_for_request(self, thinking, tools, tool_choice):
        parser = self.parser(thinking, tools)
        parser.allow_calls = frontend.tool_choice_of(tool_choice)[0] != "none"
        return parser

    def replay_after_thinking(self, grammar):
        # A commentary or a call before this self message may already have ruled out a JSON answer.
        return bool(grammar and grammar.get("tools") and grammar.get("kind") in ("json_object", "json_schema"))

    def literal_tags(self, controls):
        """None: the template itself breaks the `<|` every control token starts with, in all the text of a request."""
        return {}

    def forced_opening(self, name):
        """What follows `<|start|>assistant`: a call's message up to its parameters, or for any tool up to the name
        the model then writes in the call itself."""
        opening = f' to={name or ANY_TOOL}{MESSAGE}{CALLS}\n{INVOKE} name="'
        return opening + f'{name}">\n' if name else opening
