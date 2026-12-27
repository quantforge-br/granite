"""The long-copy check's prompts and figures, against an engine that copies what it is told to.

    python3 -m unittest tools.test_long_copy
"""
import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_copy as L  # noqa: E402
import tokenizer as T  # noqa: E402
from model_file import ModelWriter  # noqa: E402

BYTES = [T.BYTE_TO_UNICODE[b] for b in range(256)]
TEXT = " ".join(f"word{i}" for i in range(4000))
TEMPLATE = ("{% for m in messages %}{% if m.role == 'user' %}<user>{{ m.content }}</user>{% else %}"
            "{{ '<think>' if enable_thinking else '<think></think>' }}{{ m.content }}<end>{% endif %}{% endfor %}")

# An engine that speaks the serve protocol over a byte vocabulary: it finds the header of the file the prompt asks for and
# writes what follows it there. SLIP names the passage it gets wrong at token 10, FAIL the one it fails on.
ENGINE = '''#!{python}
import sys
SLIP, FAIL = {slip}, {fail}
print("INFO fake\\nREADY 1 stop", flush=True)
asked = -1
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    _, n, *keys, ids = line.split()
    assert keys == ["temperature=0", "logprobs=0"], keys
    text = bytes(map(int, ids.split(",")))
    _, asks, rest = text.rpartition(b"Write the file ")
    head = b"### file: " + rest.split(b" again, ")[0] + b"\\n"
    at = text.index(b"\\n\\n" + head) + 2 + len(head) if asks else 0
    assert text.startswith(b"<user>") and (not asks or text.endswith(b"</user><think></think>```python\\n" + head)), text[-90:]
    reply = bytearray(text[at:at + int(n)])
    if asked == FAIL:
        print("ERR out of memory", flush=True)
        continue
    if asked == SLIP:
        reply[10] ^= 1
    asked += 1
    for t in reply:
        print(f"P {{t}} -0.25\\nT {{t}}")
    print(f"DONE {{len(reply)}} {{len(text)}} 1.0 1.0 length 0 0 0", flush=True)
'''


def row(passage, got, kind="single", want=(1, 2, 3, 4), lp=-0.5, context=100, text="t"):
    return {"context": context, "text": text, "passage": passage, "kind": kind, "depth": 9, "want": list(want), "got": list(got),
            "lp": [lp] * len(got)}


class Prompts(unittest.TestCase):
    def setUp(self):
        self.tok = T.Tokenizer(BYTES, [])
        self.text = self.tok.encode(TEXT)

    def test_a_context_holds_every_file_once_and_has_the_asked_size(self):
        ids, asked = L.build(self.tok, self.text, 20000, 8, 200, 0)
        self.assertEqual(len(ids), 20000)
        self.assertEqual([q["kind"] for q in asked], ["single", "twin"] * 4)
        text = bytes(ids)
        for q in asked:
            self.assertEqual(len(q["want"]), 200)
            self.assertEqual(ids[q["depth"]:q["depth"] + 200], q["want"])
            self.assertEqual(text.count(bytes(q["want"])), 1)
            name = bytes(q["question"]).split(b"Write the file ")[1].split(b" again, ")[0]
            head = b"\n\n### file: " + name + b"\n"
            self.assertEqual(bytes(q["opening"]), b"```python" + head[1:])
            self.assertEqual(text.count(head), 1)
            self.assertTrue(text[:q["depth"]].endswith(head))

    def test_a_twin_differs_in_single_digits(self):
        ids, asked = L.build(self.tok, self.text, 20000, 2, 200, 0)
        text, want = bytes(ids), bytes(asked[1]["want"])
        start = want[:want.index(b"\n") + 1]
        self.assertEqual(text.count(start), 2)
        first = text.index(start)
        copies = [text[at:at + 200] for at in (first, text.index(start, first + 1))]
        self.assertIn(want, copies)
        differing = [i for i in range(200) if copies[0][i] != copies[1][i]]
        self.assertTrue(1 <= len(differing) <= 3, differing)
        self.assertTrue(all(chr(c[i]).isdigit() for c in copies for i in differing))

    def test_the_same_numbers_give_the_same_prompts(self):
        first = L.build(self.tok, self.text, 20000, 4, 100, 3)
        self.assertEqual(first, L.build(self.tok, self.text, 20000, 4, 100, 3))
        self.assertNotEqual(first, L.build(self.tok, self.text, 20000, 4, 100, 4))

    def test_every_line_has_a_number_to_change(self):
        rng = random.Random(1)
        for _ in range(500):
            line = L.code_line(rng)
            other = L.edited(line, rng)
            self.assertEqual(len(line), len(other))
            self.assertEqual(sum(a != b for a, b in zip(line, other)), 1)

    def test_too_small_a_context_or_text_is_refused(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            L.build(self.tok, self.text, 2000, 8, 200, 0)
        with self.assertRaisesRegex(ValueError, "--text has 50 tokens"):
            L.build(self.tok, self.text[:50], 20000, 8, 200, 0)


class Figures(unittest.TestCase):
    def rows(self, *rows):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rows.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return L.load(path)

    def test_the_first_wrong_token(self):
        self.assertEqual(L.right([1, 2, 3], [1, 2, 3]), 3)
        self.assertEqual(L.right([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(L.right([1, 2, 3], [1, 2]), 2)
        self.assertEqual(L.right([1, 2, 3], []), 0)

    def test_similarity_is_the_edit_distance(self):
        self.assertEqual(L.similarity([1, 2, 3, 4], [1, 2, 3, 4]), 1.0)
        self.assertEqual(L.similarity([1, 2, 3, 4], [1, 9, 3, 4]), 0.75)
        self.assertEqual(L.similarity([1, 2, 3, 4], [2, 3, 4, 5]), 0.5)
        self.assertEqual(L.similarity([1, 2, 3, 4], []), 0.0)

    def test_a_run(self):
        lines = L.report(self.rows(row(0, [1, 2, 3, 4]), row(1, [1, 2, 9, 4], kind="twin")))
        # one slip in the 4 + 3 tokens up to it
        self.assertRegex(lines[1], r"^ +100 all +2 +1  14\.286 \[.*\] +0\.8750  0\.50000 \[0\.50000, 0\.50000\]$")
        self.assertRegex(lines[2], r"^ +100 single +1 +1  0 \(< 75\.000\) +1\.0000 ")
        self.assertRegex(lines[3], r"^ +100 twin +1 +0  33\.333 ")

    def test_a_pair_is_the_second_minus_the_first(self):
        a = self.rows(row(0, [1, 2, 3, 4]), row(1, [1, 2, 3, 4]))
        b = self.rows(row(0, [1, 2, 3, 4], lp=-0.75), row(1, [1, 9, 3, 4], lp=-0.75))
        self.assertRegex(L.diff(a, b)[1], r"^ +100 all +2 +1 +1 +1 +0 +0  \+0\.250000 \[\+0\.250000, \+0\.250000\]$")

    def test_a_reply_with_no_right_token(self):
        rows = self.rows(row(0, []))
        self.assertRegex(L.report(rows)[1], r" 1 +0  100\.000 .* 0\.0000  0\.00000 ")
        self.assertRegex(L.diff(rows, rows)[1], r" 0 +1  \+0\.000000 ")

    def test_other_prompts_or_a_row_twice_are_refused(self):
        a = self.rows(row(0, [1]))
        for other in (row(0, [1], text="u"), row(1, [1]), row(0, [1], want=(1, 2, 3, 5))):
            with self.assertRaisesRegex(ValueError, "different prompts"):
                L.diff(a, self.rows(other))
        with self.assertRaisesRegex(ValueError, "twice"):
            self.rows(row(0, [1]), row(0, [1]))
        with self.assertRaisesRegex(ValueError, "no rows"):
            self.rows()


class Runs(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.pack = self.dir / "tiny.granite"
        w = ModelWriter(str(self.pack))
        pair = BYTES[1], BYTES[2]   # a merge the text never uses: every token stays a byte
        for name, data in T.metadata_files({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": [*BYTES, "".join(pair)],
                                            "tokenizer.ggml.merges": [" ".join(pair)],
                                            "tokenizer.chat_template": TEMPLATE}).items():
            w.add_bytes(f"tokenizer/{name}", data)
        w.add_bytes("meta", json.dumps({"gguf_kv": {"general.architecture": "nemotron_h"}}).encode())
        w.close()
        (self.dir / "text.txt").write_text(TEXT)

    def run_main(self, name, slip=-9, fail=-9, extra=()):
        engine = self.dir / f"engine-{name}"
        engine.write_text(ENGINE.format(python=sys.executable, slip=slip, fail=fail))
        engine.chmod(0o755)
        argv = ["long_copy.py", "--model", str(self.pack), "--text", str(self.dir / "text.txt"), "--out", str(self.dir / name),
                "--context", "8000,16000", "--passages", "4", "--length", "120", "--engine-bin", str(engine), *extra]
        return self.call(argv)

    def call(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err):
            code = L.main()
        return code, out.getvalue(), err.getvalue()

    def test_a_clean_run_and_one_with_a_slip(self):
        code, out, err = self.run_main("a", extra=["--", "--kv", "fp16"])
        self.assertEqual(code, 0, err)
        self.assertRegex(out, r"(?m)^ +8000 all +4 +4  0 \(< 0\.625\) +1\.0000  0\.25000 ")
        self.assertRegex(out, r"(?m)^ +16000 all +4 +4 ")
        log = (self.dir / "a" / "engine.log").read_text()
        self.assertRegex(log, r"--max-context 16384 --kv fp16$")

        code, out, err = self.run_main("b", slip=1)
        self.assertEqual(code, 0, err)
        self.assertRegex(out, r"(?m)^ +8000 twin +2 +1 ")
        code, out, err = self.call(["long_copy.py", "--diff", *(str(self.dir / n / "rows.jsonl") for n in "ab")])
        self.assertEqual(code, 0, err)
        self.assertRegex(out, r"(?m)^ +8000 all +4 +3 +3 +1 +0 +0  \+0\.000000 ")
        self.assertRegex(out, r"(?m)^ +16000 all +4 +4 +4 +0 +0 +0 ")

    def test_an_engine_that_fails(self):
        code, _, err = self.run_main("c", fail=2)
        self.assertEqual(code, 2)
        self.assertIn("ERR out of memory", err)
        self.assertEqual(len((self.dir / "c" / "rows.jsonl").read_text().splitlines()), 2)

    def test_a_run_needs_its_inputs(self):
        with self.assertRaises(SystemExit):
            self.call(["long_copy.py", "--model", str(self.pack)])
        code, _, err = self.call(["long_copy.py", "--report", str(self.dir / "missing")])
        self.assertEqual(code, 2)
        self.assertIn("missing", err)


if __name__ == "__main__":
    unittest.main()
