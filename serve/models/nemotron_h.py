"""The Nemotron Cascade 3 dialect (architecture `nemotron_h`): the release's Jinja chat template and Qwen3.5's
`<tool_call><function=...>` calls.

The prompt ends in `<think>`, or in `<think></think>` with thinking off; the template has no levels of effort. The reply is the
reasoning, `</think>`, the answer and any calls, read by the ids of their control tokens. Tool results come back in a turn
of their own role, each in `<tool_response>`.
"""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen
from serve.models.qwen4 import MARK, Qwen4Parser


class NemotronTemplate(frontend.ChatTemplate):
    """The release's template, which takes a message's content as one text."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        joined = [m if isinstance(m.get("content"), str) else dict(m, content=frontend._text_of(m.get("content"))) for m in messages]
        return super().render(joined, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


class NemotronParser(Qwen4Parser):
    """Tags by control token, as Qwen4's; the newlines after `</think>` and before a call are not the answer's, which the
    template takes stripped too."""
    trim_newlines = True


class NemotronH(Qwen):
    name = "nemotron_h"
    stop_texts = ("<|im_end|>", "</s>")
    reasoning_close = "</think>"
    effort_turn = ""
    nothink_lead = "\n"                 # a call without thinking: "<think></think>\n<tool_call>"
    call_newlines = 1
    marked_controls = MARK
    image_pad = image_start = video_pad = video_marker = ""
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template(self, source):
        return NemotronTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return NemotronParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def template_kwargs(self, kwargs):
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
