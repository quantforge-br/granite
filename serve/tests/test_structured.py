"""JSON response formats through HTTP: the request is checked, the engine gets the grammar, the text passes as is."""
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.api.structured import check_format
from serve.frontend import ChatTemplate
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models import STATED_SCHEMA, dialect_for
from serve.service import Service
from serve.util.text import ByteTokenizer


STORY = {"title": "Photobooth", "sheet": "A single continuous shot.", "cast": [],
         "boxes": [{"box": 1, "duration_ms": 15000, "new_shot": True, "beat": "Hailee changes poses.",
                    "on_screen": ["Hailee"], "references": [], "ends": "She smiles."}], "suggestions": []}


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


TEXT = {"type": "string"}
STORY_SCHEMA = object_schema({
    "title": TEXT, "sheet": TEXT, "cast": {"type": "array", "items": object_schema({"name": TEXT,
        "references": {"type": "array", "items": TEXT, "maxItems": 0}})},
    "boxes": {"type": "array", "minItems": 1, "maxItems": 1, "items": object_schema({
        "box": {"type": "integer", "minimum": 1, "maximum": 1},
        "duration_ms": {"type": "integer", "minimum": 1, "maximum": 15000}, "new_shot": {"type": "boolean"},
        "beat": TEXT, "on_screen": {"type": "array", "items": TEXT},
        "references": {"type": "array", "items": TEXT, "maxItems": 0}, "ends": TEXT})},
    "suggestions": {"type": "array", "items": object_schema({"what": TEXT, "why": TEXT,
        "boxes": {"type": "array", "items": {"type": "integer"}}, "description": TEXT})}})
FORMAT = {"type": "json_schema", "json_schema": {"name": "h3_story", "strict": True, "schema": STORY_SCHEMA}}


class References(unittest.TestCase):
    def test_the_references_the_engine_takes(self):
        def check(ref):
            schema = {"type": "object", "properties": {"next": {"$ref": ref}}, "$defs": {"a": {"type": "integer"}}}
            return check_format({"type": "json_schema", "json_schema": {"name": "a", "schema": schema}})
        for ref in ("#", "#/$defs/a"):
            self.assertTrue(check(ref), ref)
        for ref in ("#a", "", "a.json#/$defs/a", "http://a/b"):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "only local schema references"):
                check(ref)

class DeepSchemas(unittest.TestCase):
    def test_a_schema_deeper_than_the_stack(self):
        deep = {"$ref": "#/a"}
        for _ in range(5000):
            deep = {"items": deep}
        form = {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object", "x": deep}}}
        self.assertTrue(check_format(form))
        form["json_schema"]["schema"]["y"] = [{"$dynamicRef": "http://a/b"}]
        with self.assertRaisesRegex(ValueError, "only local schema references"):
            check_format(form)


class Stated(unittest.TestCase):
    """Every dialect's prompt states the schema of a json_schema format once, ahead of the client's system prompt."""
    SCHEMA = object_schema({"größe": {"type": "integer"}})
    FORM = {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}
    SAID = STATED_SCHEMA + json.dumps(SCHEMA, ensure_ascii=False)
    TOOLS = [{"name": "time", "description": "clock", "parameters": {"type": "object", "properties": {}}}]
    SOURCES = {"inkling2": "tests/fixtures/inkling2_chat_template.jinja", "muse_glimmer": "tests/fixtures/muse_glimmer_chat_template.jinja",
               "nemotron_h": "tests/fixtures/nemotron_h_chat_template.jinja", "hy_v4_flash": "tests/fixtures/hy_v4_flash_chat_template.jinja",
               "mistral5": None, "qwen4exp": None, None: "chat_template.jinja"}

    def prompt(self, arch, form, tools=None, system="Be brief."):
        dialect, source = dialect_for(arch), self.SOURCES[arch]
        messages = [{"role": "system", "content": system}] * bool(system) + [{"role": "user", "content": "x"}]
        text = (Path(__file__).resolve().parents[1] / source).read_text(encoding="utf-8") if source else ""
        return dialect.template(text).render(dialect.with_format(messages, form, tools), tools=tools)

    def test_the_system_prompt_opens_with_it(self):
        for arch in self.SOURCES:
            for system in ("Be brief.", [{"type": "text", "text": "Be brief."}]):
                with self.subTest(arch=arch, system=system):
                    self.assertEqual(self.prompt(arch, self.FORM, system=system).count(self.SAID + "\n\nBe brief."), 1)
            with self.subTest(arch=arch, system=None):
                self.assertEqual(self.prompt(arch, self.FORM, system=None).count(self.SAID), 1)

    def test_with_tools_all_but_qwen4(self):
        for arch in self.SOURCES:
            with self.subTest(arch=arch):
                self.assertEqual(self.SAID in self.prompt(arch, self.FORM, self.TOOLS), arch != "qwen4exp")

    def test_other_formats_change_nothing(self):
        for arch in self.SOURCES:
            for form in (None, {"type": "text"}, {"type": "json_object"}):
                with self.subTest(arch=arch, form=form):
                    self.assertEqual(self.prompt(arch, form), self.prompt(arch, None))
                    self.assertNotIn(STATED_SCHEMA, self.prompt(arch, form))


class Structured(unittest.TestCase):
    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read().decode()
            return response.status, data if "event-stream" in response.headers.get("Content-Type", "") else json.loads(data)

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, json.dumps(STORY), max_context=16384)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"),
                           grammar=True)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self, script=None, **kwargs):
        if script is not None:
            self.engine = self.svc.engine = MockEngine(self.tok, script, max_context=16384)
        req = {"model": "granite", "messages": [{"role": "system", "content": "Write a film plan."},
                            {"role": "user", "content": "Photobooth. 15 seconds."}],
               "response_format": FORMAT, "reasoning_effort": "none", **kwargs}
        return self.request("/v1/chat/completions", req)

    def test_schema_request_carries_the_grammar_and_no_prompt_directive(self):
        code, reply = self.chat()
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), STORY)
        self.assertEqual(self.engine.requests[-1][1]["_grammar"], {"kind": "json_schema", "schema": STORY_SCHEMA})
        self.assertNotIn("OUTPUT FORMAT REQUIREMENT", self.tok.decode(self.engine.last_prompt))

    def test_stream_with_reasoning(self):
        code, raw = self.chat("Consider the shot.</think>\n" + json.dumps(STORY), stream=True, reasoning_effort="low")
        self.assertEqual(code, 200)
        chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertEqual(json.loads(content), STORY)
        self.assertIn("reasoning_content", raw)
        self.assertIn("data: [DONE]", raw)

    def test_the_answer_is_not_checked_after_the_fact(self):
        for script in ("## Film Plan - Photobooth", '{"title":"Only a title"}'):
            code, reply = self.chat(script)
            self.assertEqual(code, 200)
            self.assertEqual(reply["choices"][0]["message"]["content"], script)

    def test_object_mode(self):
        code, reply = self.chat('{"answer":4}', response_format={"type": "json_object"})
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.requests[-1][1]["_grammar"], {"kind": "json_object"})
        # Plain text callers get no grammar.
        self.assertEqual(self.chat("Prose.", response_format={"type": "text"})[0], 200)
        self.assertIsNone(self.engine.requests[-1][1]["_grammar"])

    def test_rejected_schema_does_not_load_the_engine(self):
        with mock.patch.object(self.svc, "load") as load:
            code, _ = self.chat(response_format={"type": "json_schema"})
            self.assertEqual(code, 400)
            load.assert_not_called()

    def test_remote_refs_are_400_and_local_refs_work(self):
        remote = {"type": "object", "$ref": "https://other.example/schema"}
        fmt = {"type": "json_schema", "json_schema": {"name": "test", "strict": True, "schema": remote}}
        self.assertEqual(self.chat(response_format=fmt)[0], 400)
        schema = object_schema({"answer": {"$ref": "#/$defs/n"}})
        schema["$defs"] = {"n": {"type": "integer"}}
        fmt = {"type": "json_schema", "json_schema": {"name": "local", "schema": schema}}
        self.assertEqual(self.chat('{"answer":4}', response_format=fmt)[0], 200)

    def test_malformed_formats_are_rejected_before_loading(self):
        formats = ([], {"type": "unsupported"},
                   {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
                   {"type": "json_schema", "json_schema": {"name": "x", "strict": "true", "schema": {"type": "object"}}})
        with mock.patch.object(self.svc, "load") as load:
            for fmt in formats:
                with self.subTest(fmt=fmt):
                    self.assertEqual(self.chat(response_format=fmt)[0], 400)
            self.assertEqual(self.request("/v1/chat/completions", [])[0], 400)
            load.assert_not_called()

    def test_no_grammar_option_leaves_the_key_out(self):
        self.svc.grammar = False
        self.chat()
        self.assertEqual(self.engine.requests[-1][1]["_grammar"], {"kind": "json_schema", "schema": STORY_SCHEMA})  # strict: true
        n = len(self.engine.requests)
        status, body = self.chat(response_format={"type": "json_object"})
        self.assertEqual(status, 400)
        self.assertIn("need grammar enabled", str(body))
        self.assertEqual(len(self.engine.requests), n)    # refused before the engine


if __name__ == "__main__":
    unittest.main()
