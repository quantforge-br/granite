"""Tool-call parameters are decoded by their declared schema: text stays text where a string is allowed."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.frontend import OutputParser, parse_tool_call  # noqa: E402
from serve.models import dialect_for  # noqa: E402

NULLABLE = {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 1000}, {"type": "null"}]}
TOOL = {"name": "write_note", "parameters": {"type": "object", "properties": {
    "path": NULLABLE,
    "one": {"oneOf": [{"type": "string"}, {"type": "null"}]},
    "only": {"anyOf": [{"type": "string"}]},
    "listed": {"type": ["string", "null"]},
    "plain": {"type": "string"},
    "mixed": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "n": {"type": "integer"},
    "free": {},
}}}


def call(name, value):
    return f"<function=write_note>\n<parameter={name}>\n{value}\n</parameter>\n</function>"


class ParseToolCall(unittest.TestCase):
    def arg(self, name, value):
        return parse_tool_call(call(name, value), TOOL).arguments[name]

    def test_nullable_string_stays_text(self):
        for name in ("path", "one", "only", "listed", "plain"):
            self.assertEqual(self.arg(name, "notes/x.txt"), "notes/x.txt", name)
            self.assertEqual(self.arg(name, "123"), "123", name)
            self.assertEqual(self.arg(name, "true"), "true", name)
            self.assertEqual(self.arg(name, '["a"]'), '["a"]', name)

    def test_null_is_null_only_where_null_is_a_type(self):
        for name in ("path", "one", "listed"):
            self.assertIsNone(self.arg(name, "null"), name)
        self.assertEqual(self.arg("only", "null"), "null")
        self.assertEqual(self.arg("plain", "null"), "null")

    def test_multiline_text(self):
        self.assertEqual(self.arg("path", "a\nb"), "a\nb")

    def test_non_text_types_are_json(self):
        self.assertEqual(self.arg("count", "7"), 7)
        self.assertIsNone(self.arg("count", "null"))
        self.assertEqual(self.arg("n", "5"), 5)
        self.assertEqual(self.arg("free", "[1, 2]"), [1, 2])

    def test_two_parameters(self):
        body = ("<function=write_note>\n<parameter=path>\nnotes/x.txt\n</parameter>\n"
                "<parameter=one>\n42\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, TOOL).arguments, {"path": "notes/x.txt", "one": "42"})


class StreamedCall(unittest.TestCase):
    def run_parser(self, text, step):
        p = OutputParser(thinking=False, tools=[TOOL], stream_tools=True)
        pieces, calls = [], []
        events = []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        for e in events:
            if e.kind == "tool_args":
                pieces.append(e.text)
            elif e.kind == "tool_call":
                calls.append(e.call)
        return "".join(pieces), calls

    def check(self, name, value, want):
        text = "<tool_call>\n" + call(name, value) + "\n</tool_call>"
        for step in (1, 7, len(text)):
            streamed, calls = self.run_parser(text, step)
            self.assertEqual(json.loads(streamed), {name: want}, (name, value, step))
            self.assertEqual(calls[0].arguments, {name: want}, (name, value, step))

    def test_streamed_matches_final(self):
        self.check("path", "notes/x.txt", "notes/x.txt")
        self.check("path", "123", "123")
        self.check("path", "null", None)
        self.check("plain", "123", "123")
        self.check("n", "5", 5)
        self.check("count", "null", None)


UNION = {"name": "automation", "parameters": {"type": "object", "properties": {},
    "oneOf": [{"$ref": "#/$defs/view"}, {"$ref": "#/$defs/write"}],
    "$defs": {
        "id": {"type": "string"},
        "view": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["view"]},
                                                 "id": {"$ref": "#/$defs/id"}}},
        "write": {"oneOf": [{"$ref": "#/$defs/create"}]},
        "create": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["create"]},
                                                   "name": {"type": "string"}, "every": {"type": "integer"}}},
    }}}


class UnionParameters(unittest.TestCase):
    """Parameters sent as a oneOf union are typed by the variant that declares them."""

    def test_each_variant_types_its_parameters(self):
        body = ("<function=automation>\n<parameter=mode>\ncreate\n</parameter>\n"
                "<parameter=name>\n123\n</parameter>\n<parameter=every>\n8\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, UNION).arguments, {"mode": "create", "name": "123", "every": 8})
        body = ("<function=automation>\n<parameter=mode>\nview\n</parameter>\n"
                "<parameter=id>\n42\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, UNION).arguments, {"mode": "view", "id": "42"})

    def test_streamed(self):
        text = ("<tool_call>\n<function=automation>\n<parameter=name>\n123\n</parameter>\n"
                "<parameter=every>\n8\n</parameter>\n</function>\n</tool_call>")
        for step in (1, 7, len(text)):
            p = OutputParser(thinking=False, tools=[UNION], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"name": "123", "every": 8}, step)


class ReferencedParameters(unittest.TestCase):
    """A $ref and an enum are read as the tool-call grammar reads them: what it has written bare is text."""
    TOOL = {"name": "write", "parameters": {"type": "object", "properties": {
        "level": {"$ref": "#/$defs/Level"}, "code": {"$ref": "#/$defs/Code"}, "maybe": {"anyOf": [{"$ref": "#/$defs/Code"}, {"type": "null"}]},
        "bare": {"enum": ["1", "2"]}, "typed": {"type": "string", "enum": ["1", "2"]},
        "mixed": {"type": ["string", "null"], "enum": ["a", None]}, "count": {"$ref": "#/$defs/Count"}, "gone": {"$ref": "#/$defs/None"}},
        "$defs": {"Level": {"type": "string", "enum": ["1", "2", "3"]}, "Code": {"type": "string"}, "Count": {"type": "integer"}}}}
    VALUES = (("level", "2", "2"), ("code", "88045", "88045"), ("code", "true", "true"), ("maybe", "3.10", "3.10"), ("maybe", "null", None),
              ("bare", "1", "1"), ("typed", "1", "1"), ("mixed", '"a"', "a"), ("mixed", "null", None), ("count", "7", 7), ("gone", "7", 7))
    CALLS = {"qwen4exp": "<tool_call>\n<function=write>\n<parameter={}>\n{}\n</parameter>\n</function>\n</tool_call>",
             "nemotron_h": "<tool_call>\n<function=write>\n<parameter={}>\n{}\n</parameter>\n</function>\n</tool_call>\n",
             "muse_glimmer": ' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="{}">{}'
                             "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
             "hy_v4_flash": "<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>{}</arg_key:opensource>"
                            "<arg_value:opensource>{}</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"}

    def test_every_dialect_that_writes_values_bare(self):
        for architecture, call in self.CALLS.items():
            dialect = dialect_for(architecture)
            for name, value, want in self.VALUES:
                text = call.format(name, value)
                for tag, mark in dialect.marked_controls.items():
                    text = text.replace(tag, mark)
                with self.subTest(architecture=architecture, name=name, value=value):
                    parser = dialect.parser(False, [self.TOOL], stream_tools=True)
                    events = parser.feed(text) + parser.finish()
                    self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{name: want}])
                    self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {name: want})


if __name__ == "__main__":
    unittest.main()
