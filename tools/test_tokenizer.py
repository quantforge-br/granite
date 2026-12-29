"""The tokenizer's piece memo changes speed, never ids; the files it extracts are the same bytes on every OS.

    python3 -m unittest tools.test_tokenizer
    GRANITE_TOKENIZER_DIR=<pack>/tokenizer python3 -m unittest tools.test_tokenizer   # also the real vocabulary
"""
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokenizer as T  # noqa: E402

CORPUS = [
    "", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n",
    "你好，世界", "مرحبا", "\U0001f600\U0001f680\U0001f1fa\U0001f1f8",
    "é́ combining", "\x00\x01\x7f control", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n",
    "it's we're I'll they'd", "x" * 500,
    "<|im_start|>system\nYou are an agent.<|im_end|>\n<|im_start|>user\nread a.py<|im_end|>\n",
    "<|im_start|>assistant\n<think>\nI should read the file.\n</think>\n<tool_call>\n<function=read>\n"
    "<parameter=path>a.py</parameter>\n</function>\n</tool_call><|im_end|>\n",
    "<tool_response>\n{\"ok\": true, \"lines\": [1, 2, 3]}\n</tool_response>",
    "int main(int argc, char** argv) {\n    for (int i = 0; i < argc; ++i) printf(\"%s\\n\", argv[i]);\n}\n",
]


def synthetic(texts, n_merges=300, extra=("<think>", "</think>", "<tool_call>", "</tool_call>")):
    """A small byte-level BPE trained on `texts`, with CONTROL and USER_DEFINED literals."""
    import regex
    pre = regex.compile(T.QWEN35_PATTERN)
    words = Counter()
    for t in texts:
        for p in pre.findall(t):
            words[tuple("".join(T.BYTE_TO_UNICODE[b] for b in p.encode()))] += 1
    tokens = [T.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        (a, b), _c = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append("%s %s" % (a, b))
        tokens.append(a + b)
        new = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        words = new
    types = [1] * len(tokens)
    for lit, ty in (("<|im_start|>", 3), ("<|im_end|>", 3)) + tuple((e, 4) for e in extra):
        tokens.append(lit)
        types.append(ty)
    return tokens, merges, types


def make(tokens, merges, types, cap=None):
    tk = T.Tokenizer(tokens, merges, types)
    if cap is not None:
        tk.PIECE_CACHE_MAX = cap
    return tk


class PieceMemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic(CORPUS * 2)
        real = os.environ.get("GRANITE_TOKENIZER_DIR")
        cls.real = None
        if real:
            d = Path(real)
            vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
            toks = [None] * len(vocab)
            for t, i in vocab.items():
                toks[i] = t
            cls.real = (toks, (d / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((d / "token_type.json").read_text(encoding="utf-8")))

    def check_identical(self, data):
        plain = make(*data, cap=0)          # a full memo: nothing is remembered
        memo = make(*data)
        for rounds in range(2):             # cold, then warm
            for s in CORPUS + ["".join(CORPUS)]:
                for special in (False, True):
                    self.assertEqual(memo.encode(s, parse_special=special), plain.encode(s, parse_special=special), s[:40])
        self.assertEqual(plain._piece_ids, {})
        self.assertGreater(len(memo._piece_ids), 0)
        for s in CORPUS:
            self.assertEqual(memo.decode(memo.encode(s)), s)

    def test_identical_synthetic(self):
        self.check_identical(self.data)

    def test_identical_real_vocabulary(self):
        if self.real is None:
            self.skipTest("set GRANITE_TOKENIZER_DIR to also check the real vocabulary")
        self.check_identical(self.real)

    def test_plain_span_and_resend(self):
        memo, plain = make(*self.data), make(*self.data, cap=0)
        s = "<think>x</think> <tool_call>"
        span = [(0, 7)]
        self.assertEqual(memo.encode(s, plain=span), plain.encode(s, plain=span))
        conv = "".join(CORPUS)
        first = memo.encode(conv, parse_special=True)
        self.assertEqual(memo.encode(conv + "more", parse_special=True)[:len(first) - 1], first[:-1])

    def test_a_literal_inside_a_plain_span_hides_none_after_it(self):
        tok = make(*synthetic([], extra=("abcd", "cde")))
        self.assertEqual(tok.encode("abcde", plain=[(1, 2)]), tok.encode("ab") + [tok.special_tokens["cde"]])

    def test_an_added_token_decodes_as_its_literal(self):
        tokens, merges, types = synthetic(CORPUS, extra=("ação", "<nota>"))     # letters of the byte alphabet too
        tok = make(tokens, merges, types)
        for lit in ("ação", "<nota>", "<|im_end|>"):
            self.assertEqual(tok.token_bytes(tok.special_tokens[lit]), lit.encode("utf-8"))

    def test_an_empty_literal_matches_nowhere(self):
        tok = make(*synthetic([], extra=("", "<think>")))
        self.assertEqual(tok.encode("a<think>b"), tok.encode("a") + [tok.special_tokens["<think>"]] + tok.encode("b"))

    def test_bounded(self):
        memo = make(*self.data, cap=5)
        plain = make(*self.data, cap=0)
        for s in CORPUS:
            self.assertEqual(memo.encode(s), plain.encode(s))
        self.assertLessEqual(len(memo._piece_ids), 5)

    def test_cached_lists_not_aliased(self):
        memo = make(*self.data)
        a = memo.encode("hello world")
        a.append(-1)
        self.assertEqual(memo.encode("hello world")[-1] == -1, False)


class PreTokenizers(unittest.TestCase):
    def test_mistral5_splits_as_tekken(self):
        tokens, merges, types = synthetic(CORPUS)
        tk = T.Tokenizer(tokens, merges, types, pre="mistral5")
        self.assertTrue(tk.ignore_merges)
        self.assertEqual(tk._split("it's 1234567 MixedCASE 12\n\nx"),
                         ["it", "'s", " ", "1", "234", "567", " Mixed", "CASE", " ", "12", "\n\n", "x"])
        for s in CORPUS:
            self.assertEqual("".join(tk._split(s)), s)
            self.assertEqual(tk.decode(tk.encode(s)), s)

    def test_a_gguf_that_names_tekken_is_split_as_one(self):
        tokens, merges, types = synthetic(CORPUS)
        whole = ".\n//"             # an entry the merges do not build
        tokens.append("".join(T.BYTE_TO_UNICODE[b] for b in whole.encode()))
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": [*types, 1], "tokenizer.ggml.pre": "tekken"}
        tk = T.Tokenizer.from_metadata(md)
        self.assertEqual(tk._split("read.\n// 123 MixedCASE"), ["read", ".\n//", " ", "1", "2", "3", " Mixed", "CASE"])
        self.assertEqual(tk.encode(whole), [len(tokens) - 1])

    def test_a_pack_states_the_pattern_it_was_split_with(self):
        self.assertEqual(set(T.PRE_PATTERNS), set(T.PRE_SOURCES))
        self.assertLessEqual(T.IGNORE_MERGES, {"qwen4", *T.PRE_PATTERNS})   # qwen4's split is the default one

    def test_qwen4_takes_a_whole_entry_and_qwen35_merges(self):
        tokens, merges, types = synthetic(CORPUS)
        tokens.append("zqzq")       # an entry the merges do not build
        for pre, whole in (("qwen4", True), ("qwen35", False)):
            ids = T.Tokenizer(tokens, merges, [*types, 1], pre=pre).encode("zqzq")
            self.assertEqual(ids == [len(tokens) - 1], whole, pre)


class Extract(unittest.TestCase):
    def test_line_endings(self):
        # the engine splits merges.txt on LF: a CR left at a line's end would name a token outside the vocabulary
        tokens, merges, types = synthetic(CORPUS)
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": types, "tokenizer.chat_template": "{{ a }}\n{{ b }}\n"}
        with tempfile.TemporaryDirectory() as d:
            T.extract_metadata(md, d)
            for name in ("merges.txt", "tokenizer.json", "chat_template.jinja"):
                data = (Path(d) / "tokenizer" / name).read_bytes()
                self.assertTrue(b"\n" in data and b"\r" not in data, "%s: lines do not end in LF alone" % name)


if __name__ == "__main__":
    unittest.main()
