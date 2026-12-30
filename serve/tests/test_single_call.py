"""A request that wants at most one call in its reply (OpenAI's `parallel_tool_calls: false`, Anthropic's
`disable_parallel_tool_use`), for every dialect and API against a scripted engine that always writes two."""
from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models import dialect_for
from serve.service import Service
from serve.util.text import ByteTokenizer

SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}}
XML = "<tool_call>\n<function=write>\n<parameter=path>\n{}\n</parameter>\n</function>\n</tool_call>"
HY = ("<tool_call:opensource>write<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>{}"
      "</arg_value:opensource></tool_call:opensource>")
INVOKE = '<atem:invoke name="write">\n<atem:parameter name="path">{}</atem:parameter>\n</atem:invoke>\n'
# architecture -> (what comes before the first call, a call, what comes between two, what comes after the last)
CALLS = {"qwen4exp": ("", XML, "\n", ""), "nemotron_h": ("", XML, "\n", "\n"),
         "mistral5": ("", '[TOOL_CALLS]write[ARGS]{{"path": "{}"}}', "", ""),
         "muse_glimmer": (" to=write<|message|><atem:function_calls>\n", INVOKE, "", "</atem:function_calls>"),
         "hy_v4_flash": ("<tool_calls:opensource>", HY, "", "</tool_calls:opensource>")}
ONE = {"chat": {"parallel_tool_calls": False}, "responses": {"parallel_tool_calls": False},
       "messages": {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}}
SEVERAL = {"chat": ({}, {"parallel_tool_calls": True}, {"parallel_tool_calls": None}),
           "responses": ({}, {"parallel_tool_calls": True}),
           "messages": ({}, {"tool_choice": {"type": "auto", "disable_parallel_tool_use": False}})}


class Pieces(ByteTokenizer):
    """A tokenizer with a dialect's control tokens and tokens of any length: the texts given, each one id."""
    FIRST = 1000

    def __init__(self, dialect):
        self.SPECIALS = list(dict.fromkeys([*ByteTokenizer.SPECIALS, *dialect.marked_controls, dialect.stop_texts[0]]))
        self.pieces = []

    def decode(self, ids, errors="replace"):
        return "".join(self.pieces[t - self.FIRST] if t >= self.FIRST else super(Pieces, self).decode([t], errors) for t in ids)


class Writer(MockEngine):
    """Writes the pieces it is given, then the end of the turn, and counts what was taken before the reply was closed."""

    def __init__(self, dialect):
        super().__init__(Pieces(dialect), "", max_context=32768)
        self.stop, self.taken = self.tok.encode(dialect.stop_texts[0], parse_special=True), 0

    def write(self, pieces):
        self.tok.pieces = pieces
        self.script = [self.tok.FIRST + i for i in range(len(pieces))] + self.stop

    def generate(self, *args, **kwargs):
        self.taken = 0
        for t in super().generate(*args, **kwargs):
            self.taken += 1
            yield t


def split(architecture: str) -> dict[str, list[str]]:
    """The dialect's two calls as tokens of three sizes: all in one, one a character, and one that ends the first and writes half of the second."""
    before, call, between, after = CALLS[architecture]
    first, second = before + call.format("a.txt"), between + call.format("b.txt") + after
    for tag, mark in dialect_for(architecture).marked_controls.items():
        first, second = first.replace(tag, mark), second.replace(tag, mark)
    return {"one token": [first + second], "characters": list(first + second),
            "a token across the calls": [first[:-3], first[-3:] + second[:len(second) // 2], second[len(second) // 2:]]}


class SingleCall(unittest.TestCase):
    def server(self, architecture):
        dialect = dialect_for(architecture)
        self.engine = Writer(dialect)
        svc = Service(self.engine, self.engine.tok, ChatTemplate("{{ messages[-1].content }}"), dialect=dialect)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, api, stream=False, **extra):
        path, body = {
            "chat": ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "tools": [
                {"type": "function", "function": {"name": "write", "parameters": SCHEMA}}]}),
            "responses": ("/v1/responses", {"input": "hi", "tools": [{"type": "function", "name": "write", "parameters": SCHEMA}]}),
            "messages": ("/v1/messages", {"max_tokens": 2000, "messages": [{"role": "user", "content": "hi"}],
                                          "tools": [{"name": "write", "input_schema": SCHEMA}]})}[api]
        request = urllib.request.Request(self.base + path, data=json.dumps({"model": "granite", "stream": stream, **body, **extra}).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as r:
            return r.read().decode()

    def answer(self, api, stream, **extra):
        """(the arguments of the reply's calls, why it ended) as the client reads them."""
        raw = self.post(api, stream, **extra)
        if not stream:
            reply = json.loads(raw)
            if api == "chat":
                choice = reply["choices"][0]
                return [json.loads(c["function"]["arguments"]) for c in choice["message"].get("tool_calls", [])], choice["finish_reason"]
            if api == "messages":
                return [b["input"] for b in reply["content"] if b["type"] == "tool_use"], reply["stop_reason"]
            return [json.loads(i["arguments"]) for i in reply["output"] if i["type"] == "function_call"], reply["status"]
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        calls, end = {}, None
        for e in events:
            if api == "chat":
                for choice in e["choices"]:
                    for c in choice["delta"].get("tool_calls") or []:
                        calls[c["index"]] = calls.get(c["index"], "") + (c["function"].get("arguments") or "")
                    end = choice["finish_reason"] or end
            elif e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
                calls[e["index"]] = ""
            elif e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
                calls[e["index"]] += e["delta"]["partial_json"]
            elif e["type"] == "message_delta":
                end = e["delta"]["stop_reason"]
            elif e["type"] == "response.output_item.added" and e["item"]["type"] == "function_call":
                calls[e["output_index"]] = ""
            elif e["type"] == "response.function_call_arguments.delta":
                calls[e["output_index"]] += e["delta"]
            elif e["type"].startswith("response.") and e["type"][9:] in ("completed", "incomplete", "failed"):
                end = e["response"]["status"]
        return [json.loads(c) for c in calls.values()], end

    ENDS = {"chat": "tool_calls", "messages": "tool_use", "responses": "completed"}

    def test_the_reply_ends_with_its_first_call_and_the_next_one_is_whole(self):
        a, b = {"path": "a.txt"}, {"path": "b.txt"}
        for architecture in CALLS:
            self.server(architecture)
            for size, pieces in split(architecture).items():
                self.engine.write(pieces)
                for api, end in self.ENDS.items():
                    for stream in (False, True):
                        with self.subTest(architecture=architecture, size=size, api=api, stream=stream):
                            self.assertEqual(self.answer(api, stream, **ONE[api]), ([a], end))
                            if len(pieces) > 1:
                                self.assertLess(self.engine.taken, len(pieces))     # the engine is stopped there
                            for extra in SEVERAL[api]:
                                self.assertEqual(self.answer(api, stream, **extra), ([a, b], end))

    def test_a_value_that_is_not_a_boolean_is_a_400_before_the_stream(self):
        self.server("qwen4exp")
        for api, field, extra in (("chat", "parallel_tool_calls", {"parallel_tool_calls": "no"}),
                                  ("responses", "parallel_tool_calls", {"parallel_tool_calls": 0}),
                                  ("messages", "tool_choice.disable_parallel_tool_use",
                                   {"tool_choice": {"type": "auto", "disable_parallel_tool_use": "yes"}})):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream), self.assertRaises(urllib.error.HTTPError) as refused:
                    self.post(api, stream, **extra)
                with refused.exception as e:
                    self.assertEqual(e.code, 400)
                    self.assertIn(f"{field}: expected true or false, not", json.loads(e.read())["error"]["message"])
        self.assertEqual(self.engine.requests, [])


if __name__ == "__main__":
    unittest.main()
