"""Qwen4 through the server: each client spelling of a reasoning effort reaches the encoder's level (OpenAI
reasoning_effort, Anthropic output_config.effort and thinking.budget_tokens), and tool calls work on the OpenAI and
Anthropic routes, whole and streamed: ids, arguments, the result's continuation, and tag text that stays text."""
import json
import unittest
import urllib.request

from serve.handler import serve
from serve.tests.test_qwen4_encoder import service

PARAMS = {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}
OPENAI_TOOLS = [{"type": "function", "function": {"name": "read", "parameters": PARAMS}}]
ANTHROPIC_TOOLS = [{"name": "read", "input_schema": PARAMS}]
LS = {"type": "object", "properties": {}}
ARGS = {"path": "a <b> & \"c\".py", "n": 3}
CALL = "<tool_call>\n<function=read>\n<parameter=path>\na <b> & \"c\".py\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>"
# the effort each client spelling renders, as the encoder names it ("off": thinking off)
OPENAI_EFFORTS = {"none": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "max": "xhigh",
                  "xhigh": "xhigh"}


def post(svc, path, body):
    httpd = serve(svc, port=0)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()


def prompt_of(svc) -> str:
    """The prompt the engine was given, as text."""
    return svc.tok.decode(svc.engine.requests[-1][0])


def openai_reply(raw, stream):
    """(reasoning, content, [(id, name, arguments)])."""
    if not stream:
        m = json.loads(raw)["choices"][0]["message"]
        return (m.get("reasoning_content") or "", m.get("content") or "",
                [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []])
    ids, names, args, reasoning, text = {}, {}, {}, "", ""
    for line in raw.splitlines():
        if line.startswith("data: {"):
            for c in json.loads(line[6:])["choices"]:
                reasoning += c["delta"].get("reasoning_content") or ""
                text += c["delta"].get("content") or ""
                for tc in c["delta"].get("tool_calls") or []:
                    if tc.get("id"):
                        assert ids.setdefault(tc["index"], tc["id"]) == tc["id"], "a call's id changed mid-stream"
                    names.setdefault(tc["index"], tc.get("function", {}).get("name"))
                    args[tc["index"]] = args.get(tc["index"], "") + (tc.get("function", {}).get("arguments") or "")
    return reasoning, text, [(ids[i], names[i], json.loads(args[i])) for i in sorted(names)]


def anthropic_reply(raw, stream):
    """(thinking, text, [(id, name, input)])."""
    if not stream:
        blocks = json.loads(raw)["content"]
        return ("".join(b["thinking"] for b in blocks if b["type"] == "thinking"),
                "".join(b["text"] for b in blocks if b["type"] == "text"),
                [(b["id"], b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"])
    thinking, text, calls = "", "", []
    for line in raw.splitlines():
        if line.startswith("data: {"):
            e = json.loads(line[6:])
            if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
                calls.append([e["content_block"]["id"], e["content_block"]["name"], ""])
            elif e["type"] == "content_block_delta":
                if e["delta"]["type"] == "text_delta":
                    text += e["delta"]["text"]
                elif e["delta"]["type"] == "thinking_delta":
                    thinking += e["delta"]["thinking"]
                elif e["delta"]["type"] == "input_json_delta":
                    calls[-1][2] += e["delta"]["partial_json"]
    return thinking, text, [(i, n, json.loads(a or "{}")) for i, n, a in calls]


class EffortAliasTest(unittest.TestCase):
    """Each spelling through the request route renders the encoder's level and opens the thinking or not."""
    USER = [{"role": "user", "content": "hi"}]

    def rendered(self, path, body):
        svc = service(script="r</think>ok")
        post(svc, path, dict(body, model="q4", max_tokens=16, messages=self.USER))
        return prompt_of(svc)

    def assert_level(self, prompt, level, label):
        self.assertIn(f"Reasoning effort is set to {level}.", prompt, label)
        tail = "<|im_start|>assistant\n<think>" + ("</think>" if level == "off" else "")
        self.assertTrue(prompt.endswith(tail), (label, prompt[-40:]))

    def test_openai_reasoning_effort(self):
        for client, level in OPENAI_EFFORTS.items():
            with self.subTest(client):
                self.assert_level(self.rendered("/v1/chat/completions", {"reasoning_effort": client}), level, client)

    def test_openai_default_is_the_encoders(self):
        self.assert_level(self.rendered("/v1/chat/completions", {}), "high", "default")

    def test_anthropic_output_config_effort(self):
        for client, level in OPENAI_EFFORTS.items():
            if client == "none":
                continue
            with self.subTest(client):
                body = {"thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": client}}
                self.assert_level(self.rendered("/v1/messages", body), level, client)

    def test_anthropic_budget_tokens(self):
        for budget, level in ((1024, "low"), (2048, "low"), (4096, "high"), (8192, "high"), (16000, "high")):
            with self.subTest(budget):
                body = {"thinking": {"type": "enabled", "budget_tokens": budget}}
                self.assert_level(self.rendered("/v1/messages", body), level, budget)

    def test_anthropic_thinking_disabled(self):
        self.assert_level(self.rendered("/v1/messages", {"thinking": {"type": "disabled"}}), "off", "disabled")


class RoutesTest(unittest.TestCase):
    """Tool calls through both routes, whole and streamed."""

    def ask(self, route, stream, script, ls=False, **extra):
        """`ls`: a second tool offered, so a required choice names none. `script`: the reply, or the engine's replies
        to each run in turn."""
        svc = service(script=script)
        if isinstance(script, list):
            svc.engine.scripts = [svc.tok.encode(x, parse_special=True) for x in script]
            svc.engine.script = svc.engine.scripts[0]
        if route == "openai":
            tools = OPENAI_TOOLS + ([{"type": "function", "function": {"name": "ls", "parameters": LS}}] if ls else [])
            body = dict(model="q4", stream=stream, max_tokens=900, tools=tools,
                        messages=[{"role": "user", "content": "read it"}], **extra)
            return svc, openai_reply(post(svc, "/v1/chat/completions", body), stream)
        tools = ANTHROPIC_TOOLS + ([{"name": "ls", "input_schema": LS}] if ls else [])
        body = dict(model="q4", stream=stream, max_tokens=900, tools=tools,
                    messages=[{"role": "user", "content": "read it"}], **extra)
        return svc, anthropic_reply(post(svc, "/v1/messages", body), stream)

    def test_a_call_after_the_thinking(self):
        for route in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    _, (r, c, calls) = self.ask(route, stream, "need the file</think>Reading." + CALL)
                    self.assertEqual((r, c), ("need the file", "Reading."))
                    self.assertEqual([(n, a) for _, n, a in calls], [("read", ARGS)])
                    self.assertTrue(calls[0][0])

    def test_parallel_calls_get_their_own_ids(self):
        two = CALL + "\n" + CALL.replace("<parameter=n>\n3\n", "<parameter=n>\n4\n")
        for route in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    _, (r, c, calls) = self.ask(route, stream, "two</think>" + two)
                    self.assertEqual([a["n"] for _, _, a in calls], [3, 4])
                    self.assertEqual(c, "")
                    self.assertEqual(len({i for i, _, _ in calls}), 2)

    def test_tag_text_is_not_a_call(self):
        # the reply's tags are text here: the engine writes their bytes, not their control tokens
        prose = "Write " + CALL + " to call it."
        for route in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    svc = service()
                    ids = svc.tok.encode("hm", parse_special=False) + svc.tok.encode("</think>", parse_special=True) + \
                        svc.tok.encode(prose, parse_special=False) + svc.tok.encode("<|im_end|>", parse_special=True)
                    svc.engine.script = svc.engine.scripts[0] = ids
                    if route == "openai":
                        body = dict(model="q4", stream=stream, max_tokens=900, tools=OPENAI_TOOLS,
                                    messages=[{"role": "user", "content": "how?"}])
                        r, c, calls = openai_reply(post(svc, "/v1/chat/completions", body), stream)
                    else:
                        body = dict(model="q4", stream=stream, max_tokens=900, tools=ANTHROPIC_TOOLS,
                                    messages=[{"role": "user", "content": "how?"}])
                        r, c, calls = anthropic_reply(post(svc, "/v1/messages", body), stream)
                    self.assertEqual((r, c, calls), ("hm", prose, []))

    def test_none_keeps_call_tokens_in_reasoning_and_content(self):
        thought, answer = "Thinking.\n" + CALL, "Example.\n" + CALL + "\nDone."
        for route, choice in (("openai", "none"), ("anthropic", {"type": "none"})):
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    _, got = self.ask(route, stream, thought + "</think>" + answer, tool_choice=choice)
                    self.assertEqual(got, (thought, answer, []))

    def test_a_required_choice_opens_the_call(self):
        # any tool: the prompt ends with the call's opening only, and the model names the tool
        rest = CALL[len("<tool_call>\n"):]
        for route, extra in (("openai", {"tool_choice": "required", "reasoning_effort": "none"}),
                             ("anthropic", {"tool_choice": {"type": "any"}, "thinking": {"type": "disabled"}})):
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    svc, (r, c, calls) = self.ask(route, stream, rest, ls=True, **extra)
                    self.assertTrue(prompt_of(svc).endswith("<think></think><tool_call>\n"))
                    self.assertEqual([(n, a) for _, n, a in calls], [("read", ARGS)])

    def test_a_named_choice_writes_the_name(self):
        rest = CALL[len("<tool_call>\n<function=read>\n"):]
        for route, extra in (("openai", {"tool_choice": {"type": "function", "function": {"name": "read"}},
                                         "reasoning_effort": "none"}),
                             ("anthropic", {"tool_choice": {"type": "tool", "name": "read"}, "thinking": {"type": "disabled"}})):
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    svc, (r, c, calls) = self.ask(route, stream, rest, ls=True, **extra)
                    self.assertTrue(prompt_of(svc).endswith("<think></think><tool_call>\n<function=read>\n"))
                    self.assertEqual([(n, a) for _, n, a in calls], [("read", ARGS)])

    def test_a_forced_call_after_the_thinking(self):
        # with thinking on, the server writes the opening once the thinking closes, and the engine goes on from there
        rest = CALL[len("<tool_call>\n"):] + "<|im_end|>"
        for stream in (False, True):
            with self.subTest(stream=stream):
                svc, (r, c, calls) = self.ask("openai", stream, ["hm</think>", rest], ls=True, tool_choice="required")
                self.assertEqual((r, c), ("hm", ""))
                self.assertEqual([(n, a) for _, n, a in calls], [("read", ARGS)])
                self.assertTrue(prompt_of(svc).endswith("<think>hm</think><tool_call>\n"))

    def test_the_result_continues_the_conversation(self):
        # the call as the client sends it back, then its result: the encoder writes both in the next prompt
        svc = service(script="ok</think>Got it.")
        history = [{"role": "user", "content": "read it"},
                   {"role": "assistant", "content": "Reading.", "reasoning_content": "need the file",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "read", "arguments": json.dumps(ARGS)}}]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "print('hi')"}]
        r, c, _ = openai_reply(post(svc, "/v1/chat/completions", dict(model="q4", max_tokens=64, tools=OPENAI_TOOLS,
                                                                      messages=history)), False)
        self.assertEqual(c, "Got it.")
        prompt = prompt_of(svc)
        self.assertIn("<think>need the file</think>Reading." + CALL + "<|im_end|>\n", prompt)
        self.assertIn("<|im_start|>tool\nprint('hi')\n<|im_end|>\n", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"))

    def test_the_result_continues_the_conversation_on_anthropic(self):
        svc = service(script="ok</think>Got it.")
        history = [{"role": "user", "content": "read it"},
                   {"role": "assistant", "content": [{"type": "text", "text": "Reading."},
                                                     {"type": "tool_use", "id": "toolu_1", "name": "read", "input": ARGS}]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "print('hi')"}]}]
        _, c, _ = anthropic_reply(post(svc, "/v1/messages", dict(model="q4", max_tokens=64, tools=ANTHROPIC_TOOLS,
                                                                 messages=history)), False)
        self.assertEqual(c, "Got it.")
        prompt = prompt_of(svc)
        self.assertIn("Reading." + CALL + "<|im_end|>\n", prompt)
        self.assertIn("<|im_start|>tool\nprint('hi')\n<|im_end|>\n", prompt)


if __name__ == "__main__":
    unittest.main()
