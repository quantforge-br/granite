"""The Mistral 5 dialect: prompts as the release's v15 instruct tokenizer writes them (mistral_common has no Jinja
template), `[THINK]` reasoning the model opens itself, and calls written `[TOOL_CALLS]NAME[ARGS]{json}`.

A conversation renders as

    <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer</s>
    [INST]user[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]

the tools and the settings ahead of the first user turn (of the first turn that is not the system's, where the user has
none). Consecutive user messages are one turn and consecutive assistant messages one reply, their texts a blank line
apart, as the release's request normalizer aggregates them. Each piece of text is tokenized on its own, as the instruct
tokenizer encodes each, and control-token text inside it is text. A picture in a user turn is one `[IMG]` the server
expands to the engine's rows (the engine hands back the whole block, its breaks and its end included).
"""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
TOOLS, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
SETTINGS, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
THINK, THINK_END = "[THINK]", "[/THINK]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMAGE = "[IMG]"
EFFORTS = ("low", "high", "max")      # the settings' reasoning_effort values; `high` is the release's default
TURN_JOIN = "\n\n"                    # between the texts of consecutive messages of one role
# the control tokens a reply is read by, as the marks the Detokenizer writes for their ids: the same text spelled in
# ordinary tokens (a quoted example, a string in a call's arguments) is text
MARK = {tag: chr(0xF2500 + k) for k, tag in enumerate((THINK, THINK_END, CALL, ARGS))}
_TAGS = str.maketrans({mark: tag for tag, mark in MARK.items()})
_NO_NAME = re.compile("[\n{" + "".join(MARK.values()) + "]")     # what no tool's name holds


def _text(content) -> list:
    """A message's content as its pieces: text strings and None for each picture."""
    if content is None:
        return []
    if isinstance(content, str):
        return [str(content)] if content else []
    out: list = []
    for part in content:
        if part.get("type") == "image":
            out.append(None)
        elif part.get("text"):
            if out and isinstance(out[-1], str):
                out[-1] += part["text"]           # text parts join, as the instruct tokenizer reads them
            else:
                out.append(part["text"])
    return out


def _join(out: list, pieces: list) -> None:
    """Add one message's pieces to its turn's: a blank line between its text and the text right before it; none after a
    picture or a thinking block."""
    for n, p in enumerate(pieces):
        if isinstance(p, str) and out and isinstance(out[-1], str):
            out[-1] += (TURN_JOIN if n == 0 else "") + p
        else:
            out.append(p)


def _tool(t: dict) -> dict:
    return {"type": "function", "function": {"name": t.get("name", ""), "description": t.get("description", ""),
                                             "parameters": t.get("parameters", {})}}


def _arguments(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except ValueError:
            return a
    return a


def _system_where_taken(messages: list[dict]) -> list[dict]:
    """The release takes a system message first and after a user's, and refuses one after a reply or a tool result:
    there it is a user message in its place."""
    out, before = [], None              # `before`: the role the system messages in a row follow
    for m in messages:
        if m.get("role") != "system":
            before = m.get("role")
        elif before in ("assistant", "tool"):
            m = dict(m, role="user")
        out.append(m)
    return out


class Mistral5Template:
    """Renders messages as the v15 instruct tokenizer encodes them. `reasoning_effort` is low, high or max; thinking
    off renders as low, the least the release knows (it has no switch)."""

    source = "mistral5 encoder (serve/models/mistral5.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None,
                     preserve_thinking=True, **_) -> tuple[str, list]:
        effort = "low" if enable_thinking is False else (reasoning_effort or "high")
        if effort not in EFFORTS:
            raise frontend.TemplateRequestError(f"reasoning_effort {effort!r}: use one of {', '.join(EFFORTS)}")
        segs: list[tuple[str, bool]] = [(BOS, True)]       # (text, special): special text is the template's own

        def ctl(t):
            segs.append((t, True))

        def data(t):
            if t:
                segs.append((t, False))

        def head():
            if tools:
                ctl(TOOLS)
                data(json.dumps([_tool(t) for t in tools], ensure_ascii=False))
                ctl(TOOLS_END)
            ctl(SETTINGS)
            data(json.dumps({"reasoning_effort": effort}, ensure_ascii=False))
            ctl(SETTINGS_END)
        messages = _system_where_taken(messages)
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last_user = users[-1] if users else -1
        head_at = next(iter(users or (i for i, m in enumerate(messages) if m.get("role") != "system")), len(messages))
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m.get("role")
            end = i + 1
            while role in ("user", "assistant") and end < len(messages) and messages[end].get("role") == role:
                end += 1
            if i == head_at:
                head()
            run, first, i = messages[i:end], i, end
            if role == "system":
                ctl(SYSTEM)
                for p in _text(m.get("content")):
                    data(p or "")
                ctl(SYSTEM_END)
            elif role == "user":
                pieces: list = []
                for u in run:
                    _join(pieces, _text(u.get("content")))
                ctl(INST)
                for p in pieces:
                    if p is None:
                        ctl(IMAGE)
                    else:
                        data(p)
                ctl(INST_END)
            elif role == "assistant":
                pieces = []                             # text, and (thinking,) for a block kept in the prompt
                for n, a in enumerate(run, first):
                    rc = a.get("reasoning_content")
                    if rc and (preserve_thinking is not False or n > last_user):
                        pieces.append((rc,))
                    if None in _text(a.get("content")):
                        raise frontend.TemplateRequestError("an assistant message cannot hold an image")
                    text = "".join(p for p in _text(a.get("content")) if p)
                    _join(pieces, [text] if text else [])
                if pieces and isinstance(pieces[-1], str):
                    pieces[-1] = pieces[-1].rstrip(" ")
                for p in pieces:
                    if isinstance(p, tuple):
                        ctl(THINK)
                        data(p[0])
                        ctl(THINK_END)
                    else:
                        data(p)
                for a in run:
                    for c in a.get("tool_calls") or []:
                        f = c.get("function", c)
                        ctl(CALL)
                        data(f.get("name", ""))
                        ctl(ARGS)
                        data(json.dumps(_arguments(f.get("arguments", {})), ensure_ascii=False))
                ctl(EOS)
            elif role == "tool":
                ctl(RESULTS)
                for p in _text(m.get("content")):
                    if p is None:
                        ctl(IMAGE)               # a picture in a result keeps its place, like one in a user turn
                    else:
                        data(p)
                ctl(RESULTS_END)
            else:
                raise frontend.TemplateRequestError(f"unknown role {role!r}")
        if head_at == len(messages):
            head()
        texts, plain, at = [], [], 0
        for text, special in segs:
            if not special:
                plain.append((at, at + len(text)))
            texts.append(text)
            at += len(text)
        return "".join(texts), plain


class Mistral5Parser:
    """Incremental parser of the model's text, fed the Detokenizer's marks for its control tokens (MARK). `state` is
    "reasoning", "content" or "call". The model opens its thinking with [THINK] and closes it with [/THINK]; a call is
    [TOOL_CALLS]NAME[ARGS] then its arguments as one JSON object. The arguments stream as they come, up to where they
    can be closed: those of a call that is cut off or malformed are closed there, it gets no "tool_call", and what the
    model wrote after a mistake is text."""

    content_marks = MARK[THINK] + MARK[CALL]

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.call: ToolCall | None = None   # the call whose arguments are being read
        self.raw = ""                       # its arguments so far
        self.json = frontend.JsonPrefix()   # reads them: up to where they can be closed, and their end
        self.streamed = 0                   # characters of them already streamed
        self.lead = True                    # nothing of the answer written since the reply's start or a call: newlines are format

    def _emit(self, out: list, kind: str, text: str) -> None:
        if kind == "content" and self.lead:
            text = text.lstrip("\n")
        if not text:
            return
        if kind == "content":
            self.lead = False
        out.append(Event(kind, text.translate(_TAGS)))

    def _text(self, out: list, marks: str) -> str:
        """The reasoning or answer text up to the first of `marks`, which is returned (nothing when none has come)."""
        at = min((i for m in marks if (i := self.buf.find(m)) >= 0), default=len(self.buf))
        self._emit(out, self.state, self.buf[:at])
        mark, self.buf = self.buf[at:at + 1], self.buf[at + 1:]
        return mark

    def _name(self, out: list, final: bool) -> bool:
        """The call's name, up to [ARGS]; without one, the opener and what follows it are text."""
        self.buf = self.buf.lstrip()
        stop = _NO_NAME.search(self.buf)
        if stop is None and not final:
            return False
        at = stop.start() if stop else len(self.buf)
        if stop and stop.group() == MARK[ARGS]:
            self.call, self.raw, self.streamed = ToolCall(self.buf[:at].strip(), {}), "", 0
            self.json = frontend.JsonPrefix()
            self.buf = self.buf[at + 1:]
            return True
        self.state = "content"
        self._emit(out, "content", CALL + self.buf[:at])
        self.buf = self.buf[at:]
        return bool(self.buf)

    def _stream(self, out: list, text: str) -> None:
        if self.stream_tools and text:
            if not self.streamed:
                out.append(Event("tool_start", call=self.call))
            out.append(Event("tool_args", text, call=self.call))
            self.streamed += len(text)

    def _args(self, out: list, final: bool) -> bool:
        """The call's arguments, up to the end of their object; a mistake, the next call or the reply's end cuts them off."""
        cut = self.buf.find(MARK[CALL])
        rest = "" if cut < 0 else self.buf[cut:]
        new = self.buf[:len(self.buf) - len(rest)].translate(_TAGS)
        new = new if self.raw else new.lstrip() or ("{}" if rest or final else "")     # nothing written: no arguments
        self.raw += new
        self.json.feed(new)
        if self.raw and self.raw[0] != "{":     # no arguments: the text as the model wrote it
            self.buf, self.state = self.raw + rest, "content"
            self._emit(out, "content", CALL + self.call.name + ARGS)
            self.call = None
            return True
        over = self.json.state in ("end", "bad")
        self.buf = self.raw[self.json.safe:] + rest if over else rest
        self._stream(out, self.raw[self.streamed:self.json.safe])
        if not (over or rest or final):
            return False
        if self.json.state == "end":
            try:
                self.call.arguments = json.loads(self.raw[:self.json.safe])
                out.append(Event("tool_call", call=self.call))
            except ValueError:                  # such as a line break inside a string
                pass
        else:
            self._stream(out, self.json.closer)
        self.call, self.state, self.lead = None, "content", True
        return True

    def _step(self, out: list, final: bool) -> bool:
        if self.state == "call":
            return self._name(out, final) if self.call is None else self._args(out, final)
        if not self.buf:
            return False
        if self.state == "reasoning":
            if self._text(out, MARK[THINK_END]):
                self.state = "content"
        elif mark := self._text(out, self.content_marks):
            self.state = "reasoning" if mark == MARK[THINK] else "call"
        return True

    def feed(self, delta: str) -> list:
        self.buf += delta
        out: list = []
        while self._step(out, False):
            pass
        return out

    def finish(self) -> list:
        out: list = []
        while self._step(out, True):
            pass
        return out


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = (EOS,)
    reasoning_close = THINK_END
    reply_opening = THINK
    thinks_in_reply = True
    next_turn = (EOS, INST, CALL, RESULTS)
    reasoning_ban = THINK
    marked_controls = MARK
    call_newlines = 0
    image_pad = IMAGE
    image_start = ""                  # every [IMG] the template writes is a picture: the server expands it to its rows
    in_engine_vision = True
    vision_layers_key = "mistral5.vision.block_count"
    none_effort = True                # thinking off renders as the lowest level, and the model still opens its block
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the settings name it: low, high (also medium, the release's default) and max."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}.get(level, level)

    def template(self, source):
        return Mistral5Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def parser_for_request(self, thinking, tools, tool_choice):
        parser = self.parser(thinking, tools)
        if frontend.tool_choice_of(tool_choice)[0] == "none":
            parser.content_marks = MARK[THINK]    # [TOOL_CALLS] and [ARGS] stay in the text
        return parser

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + (f"{name}{ARGS}" if name else "")
