"""Per-model chat dialects: how a model's prompt is rendered, its output parsed and its turn ended.

The server picks one from the model file's architecture; a file of an unknown architecture is refused.
"""
from __future__ import annotations

import json

STATED_SCHEMA = "Your output should be an instance of a JSON object following this schema: "     # Mistral's API's own words


class Dialect:
    name = ""
    stop_texts: tuple[str, ...] = ()        # texts that end the model's turn
    reasoning_close = ""                    # closes thinking the model left open, or that reached its budget or repeats one token
    reply_opening = ""                      # what a thinking reply starts with, where the model writes it itself
    # how a next prompt goes on after a reply: the token that ends it and the one that opens a user turn, then (or
    # neither) the token of a call and the one that opens its result
    next_turn: tuple[str, ...] = ()
    nothink_lead = ""                       # text between a no-thinking prompt and a forced call's opening
    call_newlines = 2                       # newlines the model writes between its thinking and a call
    image_pad = "<|image_pad|>"             # the prompt token that stands for one row of an image's embeddings
    image_start = "<|vision_start|>"        # the token an image's pad run follows ("" : every pad is an image row)
    video_pad = ""                          # the prompt token for one row of a video group ("": the model reads no video)
    video_marker = ""                       # what the template writes for a video, replaced by video_text
    in_engine_vision = False                # granite-vision cannot run its encoder: only --vision dynamic
    vision_layers_key = ""                  # a meta key that says the pack carries that encoder's own weights (no vision/mmproj)
    effort_turn = ""                        # a trailing turn that states the reasoning effort ("{}" for its text)
    marked_controls: dict[str, str] = {}    # tokens the reply parser reads by id -> the mark the Detokenizer writes for each
    thinks_in_reply = False                 # it opens its thinking itself: the grammar is told when it is off
    minimal_effort = False                  # the template has a `minimal` level (else minimal is thinking off)
    states_schema_with_tools = True         # a json_schema format is stated in the prompt also when tools are offered
    # what the model's template does with a conversation, as llama.cpp's /props `chat_template_caps` names it
    caps = {"supports_tool_calls": False, "supports_parallel_tool_calls": False, "supports_reasoning_effort": False,
            "supports_system_role": False, "supports_preserve_reasoning": False}

    def template_kwargs(self, kwargs: dict) -> dict:
        """The frontend's template kwargs as this model's template names them: `preserve_reasoning` (keep earlier
        turns' thinking in the prompt) becomes the template's own switch."""
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["preserve_thinking"] = out.pop("preserve_reasoning")
        return out

    def effort_level(self, level):
        """The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return "xhigh" if level in ("high", "max") else level

    def with_format(self, messages: list, response_format, tools) -> list:
        """The messages of a request with this (checked) response_format: under json_schema the system prompt opens with
        the schema, which the grammar enforces but the model would not know of while it thinks."""
        if not response_format or response_format["type"] != "json_schema" or tools and not self.states_schema_with_tools:
            return messages
        stated = STATED_SCHEMA + json.dumps(response_format["json_schema"]["schema"], ensure_ascii=False)
        first = messages[0] if messages and messages[0].get("role") == "system" else None
        system = first.get("content") if first else None
        if isinstance(system, str) and system:
            stated += "\n\n" + system
        elif system:                    # content parts, in one with the first: a template may set each apart
            head = system[0].get("text")
            stated = [{"type": "text", "text": f"{stated}\n\n{head}" if head else stated}, *system[1 if head else 0:]]
        return [{"role": "system", "content": stated}, *messages[1 if first else 0:]]

    def template(self, source: str):
        """The prompt renderer: an object with `render(messages, tools=, add_generation_prompt=, **kwargs)` and
        `source`. `source` is the model's exported template text, which a dialect may ignore."""
        raise NotImplementedError

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        """An incremental output parser: `feed(text)` and `finish()` return events; `state` and `buf` tell the
        server where it is."""
        raise NotImplementedError

    def parser_for_request(self, thinking: bool, tools: list[dict] | None, tool_choice):
        """A dialect may need to distinguish an explicit "none" from a request with no tool schemas."""
        return self.parser(thinking, tools, stream_tools=True)

    def replay_after_thinking(self, grammar: dict | None) -> bool:
        """Whether the grammar needs the reply so far when the server closes the thinking."""
        return False

    def literal_tags(self, controls) -> dict[str, str]:
        """Texts that stay plain text inside a message, with the private-use mark standing for each while the
        prompt is rendered."""
        raise NotImplementedError

    def video_text(self, times: list[float], rows: int) -> str:
        """The prompt text for a video in place of video_marker: per two-frame group its time (seconds) and its run of
        `rows` video pads."""
        raise NotImplementedError

    def forced_opening(self, name: str | None) -> str:
        """The text that opens a call to tool `name` (None: any tool), for a forced tool choice."""
        raise NotImplementedError


def dialect_for(arch: str | None) -> Dialect:
    """The dialect of a model file's architecture; None (no file: the mock engine) is the plain chat-template one."""
    if arch in ("inkling2", "inkling2_loop"):   # a pack's name for it, llama.cpp's
        from serve.models.inkling2 import Inkling2
        return Inkling2()
    if arch == "hy_v4_flash":
        from serve.models.hy_v4_flash import HyV4Flash
        return HyV4Flash()
    if arch == "mistral5":
        from serve.models.mistral5 import Mistral5
        return Mistral5()
    if arch == "muse_glimmer":
        from serve.models.muse_glimmer import MuseGlimmer
        return MuseGlimmer()
    if arch == "nemotron_h":
        from serve.models.nemotron_h import NemotronH
        return NemotronH()
    if arch == "qwen4exp":
        from serve.models.qwen4 import Qwen4
        return Qwen4()
    if arch is None:
        from serve.models.qwen import Qwen
        return Qwen()
    raise ValueError(f"no dialect for architecture {arch!r}")
