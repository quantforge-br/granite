#!/usr/bin/env python3
"""Does a model copy passages from deep in a long context word for word?

Teacher-forced scores put the right token before each row, so they do not show a copy that leaves its source. Here the
model writes on its own: made-up code files stand in a long text, and the model is asked for each of them again, greedy.
Nothing in a file can be guessed, so every token has to come out of the cache. Half of the files (`twin`) stand in the
text in two revisions that differ in a digit or so every fourth line, and only the header says which one is asked for.
The text and the question are a user's turn in the model's own chat template, with thinking off (or at its least), and the
reply is opened up to the file's header.

  python3 tools/long_copy.py --model FILE.granite --text FILE [FILE ...] --out DIR [--context 32768,131072]
                             [--passages 24] [--length 256] [--seed 0] [--engine-bin BIN] [-- ENGINE ARGS...]
  python3 tools/long_copy.py --report DIR/rows.jsonl             # summary of a finished run
  python3 tools/long_copy.py --diff A/rows.jsonl B/rows.jsonl    # B against A, passage by passage

`--text` is ordinary text that does not repeat, at least as long as the largest context. The same model, text and
numbers give the same prompts, so two builds or two cache formats are compared on equal requests. The flags after `--`
go to the engine (--gpu, --kv, --drafter, --spec); --max-context is sized for the run unless given.

Reported:
  clean        passages without a wrong token
  slips/100    first wrong tokens per 100 tokens written up to them; a run without one shows the 95% bound, 3 / tokens
  similarity   1 - edit distance / length, over the whole passage
  NLL/token    of the tokens before the first wrong one: it moves before the copies break

The other intervals (95%) resample passages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from greedy_identity import set_args  # noqa: E402
from serve.engine import modelfile  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from tokenizer import Tokenizer  # noqa: E402

ENGINE_BIN = HERE.parent / "bin" / "granite"
DRAWS = 2000
WORDS = ("amber anchor basin birch canyon cedar cobalt copper delta ember falcon fjord garnet harbor hollow indigo juniper "
         "lantern larch marble meadow mosaic onyx orchard pebble prairie quartz raven ridge saffron thistle tundra violet "
         "walnut willow zephyr").split()


class EngineError(Exception):
    pass


# ------------------------------------------------------------------ the passages
def code_line(rng: random.Random) -> str:
    """A line of code-like text with random names and numbers."""
    a, b, c, d = (rng.choice(WORDS) for _ in range(4))
    n, m = rng.randrange(100, 10000), rng.randrange(100, 10000)
    return rng.choice((
        f'    {a}_{b} = {c}.{d}("{b}-{n}", limit={m}, timeout={rng.randrange(1, 99)}.{rng.randrange(10, 99)})',
        f'    if {a}_{b} > {n}: return {c}[{m}:{m + rng.randrange(1, 90)}]',
        f'    {a}["{b}_{n}"] = 0x{rng.randrange(1 << 20, 1 << 24):06x} + {m}  # {c} {d}',
        f'    log.info("{a} {b} %d of {n}", {c}.{d}_{m})',
        f'    assert {a}.{b}({n}, "{c}/{d}") == {m}',
    ))


def edited(line: str, rng: random.Random) -> str:
    """The line with one digit of its longest number changed."""
    number = max(re.finditer(r"\d+", line), key=lambda m: len(m.group()))
    at = rng.randrange(number.start(), number.end())
    return line[:at] + rng.choice([d for d in "123456789" if d != line[at]]) + line[at + 1:]


def header(name: str) -> str:
    return f"### file: {name}\n"


def build(tok: Tokenizer, text: list[int], context: int, passages: int, length: int, seed: int) -> tuple[list[int], list[dict]]:
    """The ids of a context of `context` tokens, and per passage its kind, its depth, the ids asked for, the ids of the
    question that follows the context in the same turn and those the reply is opened with."""
    rng = random.Random(f"{seed} {context}")
    blocks, asked = [], []
    for i in range(passages):
        path = f"{rng.choice(WORDS)}/{rng.choice(WORDS)}_{i}{rng.randrange(10, 99)}.py"
        lines = [f"def {rng.choice(WORDS)}_{rng.randrange(100, 1000)}({rng.choice(WORDS)}):"]
        while len(want := tok.encode("\n".join(lines) + "\n")) < length:
            lines.append(code_line(rng))
        kind = "twin" if i % 2 else "single"
        name = path
        if kind == "twin":
            old = rng.randrange(1, 50)
            revisions = [old, old + 1]
            rng.shuffle(revisions)
            name = f"{path}, revision {revisions[0]}"
            other = [edited(line, rng) if k % 4 == 2 else line for k, line in enumerate(lines)]
            blocks.append((None, f"{path}, revision {revisions[1]}", tok.encode("\n".join(other) + "\n")))
        blocks.append((i, name, want))
        asked.append({"passage": i, "kind": kind, "want": want[:length],
                      "question": tok.encode(f"\n\nWrite the file {name} again, copied exactly, in one code block."),
                      "opening": tok.encode("```python\n" + header(name))})
    rng.shuffle(blocks)

    end = tok.encode("### end of file\n\n")
    blocks = [(i, tok.encode("\n\n" + header(name)), body) for i, name, body in blocks]
    room = context - sum(len(head) + len(body) + len(end) for _, head, body in blocks)
    if room < context // 2:
        raise ValueError(f"a context of {context} tokens is too short: the files would take {context - room} of them")
    if len(text) < room:
        raise ValueError(f"--text has {len(text)} tokens; a context of {context} needs {room}")
    ids: list[int] = []
    for k, (i, head, body) in enumerate(blocks):
        ids += text[room * k // len(blocks):room * (k + 1) // len(blocks)] + head
        if i is not None:
            asked[i]["depth"] = len(ids)
        ids += body + end
    return ids, asked


def load_tokenizer(files: dict[str, bytes]) -> Tokenizer:
    vocab, types, config = (json.loads(files[f"{n}.json"]) for n in ("vocab", "token_type", "tokenizer"))
    return Tokenizer(sorted(vocab, key=vocab.get), files["merges.txt"].decode("utf-8").split("\n"), types, config["pre"])


def turn(inputs: modelfile.ModelInputs, tok: Tokenizer) -> tuple[list[int], list[int]]:
    """The ids before a user's text and those between it and the reply, cut out of a finished turn: there the template itself
    writes what stands between a question and an answer without thinking."""
    dialect = dialect_for(inputs.meta["gguf_kv"]["general.architecture"])
    template = dialect.template(inputs.tokenizer.get("chat_template.jinja", b"").decode("utf-8"))
    asked, reply = "@asked@", "@reply@"
    done = template.render([{"role": "user", "content": asked}, {"role": "assistant", "content": reply}],
                           add_generation_prompt=False, current_date="2026-01-01",   # the same prompt on any day
                           **dialect.template_kwargs({"enable_thinking": False}))
    before, rest = done.split(asked)
    between, _ = rest.split(reply)
    return tok.encode(before, parse_special=True), tok.encode(between, parse_special=True)


# ------------------------------------------------------------------ the engine
def generate(proc: subprocess.Popen, ids: list[int], tokens: int) -> tuple[list[int], list[float]]:
    """One greedy request: the tokens and their log probabilities."""
    proc.stdin.write(f"GEN {tokens} temperature=0 logprobs=0 {','.join(map(str, ids))}\n")
    proc.stdin.flush()
    got: list[int] = []
    lps: list[float] = []
    for line in proc.stdout:
        f = line.split()
        if not f:
            continue
        if f[0] == "P":
            lps.append(float(f[2]))
        elif f[0] == "T":
            got.append(int(f[1]))
        elif f[0] == "DONE":
            if len(lps) != len(got):
                raise EngineError(f"{len(got)} tokens with {len(lps)} log probabilities")
            return got, lps
        elif f[0] == "ERR":
            raise EngineError(line.strip())
    raise EngineError("the engine ended during a request")


def run(a: argparse.Namespace, extra: list[str]) -> int:
    contexts = sorted({int(c) for c in a.context.split(",")})
    inputs = modelfile.read_inputs(a.model)
    tok = load_tokenizer(inputs.tokenizer)
    before, after = turn(inputs, tok)
    source = "\n".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in a.text)
    text = tok.encode(source[:8 * contexts[-1]])
    prompts = [(c, *build(tok, text, c, a.passages, a.length, a.seed)) for c in contexts]

    longest = max(len(before + ids + q["question"] + after + q["opening"]) for _, ids, asked in prompts for q in asked) + a.length
    args = set_args(["--model", str(Path(a.model).resolve()), "--max-context", str((longest // 1024 + 1) * 1024)], extra)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = out / "rows.jsonl"
    with open(out / "engine.log", "w") as log, open(rows, "w") as f:
        log.write(f"long_copy: engine={a.engine_bin} args={' '.join(args)}\n")
        log.flush()
        proc = subprocess.Popen([a.engine_bin, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                text=True, bufsize=1)
        try:
            if not any(line.startswith("READY") for line in iter(proc.stdout.readline, "")):
                raise EngineError("the engine ended before READY")
            for context, ids, asked in prompts:
                t = time.time()
                generate(proc, before + ids, 1)   # leaves a checkpoint at the context's end, where every question goes on
                print(f"context {context}: read in {time.time() - t:.1f} s", file=sys.stderr, flush=True)
                key = hashlib.sha256(",".join(map(str, before + ids + after)).encode()).hexdigest()[:16]
                for q in asked:
                    t = time.time()
                    got, lps = generate(proc, before + ids + q["question"] + after + q["opening"], a.length)
                    f.write(json.dumps({"context": context, "text": key, **{k: q[k] for k in ("passage", "kind", "depth", "want")},
                                        "got": got, "lp": lps}) + "\n")
                    f.flush()
                    print(f"  passage {q['passage']} ({q['kind']}, at {q['depth']}): {right(q['want'], got)} of {a.length} "
                          f"in {time.time() - t:.1f} s", file=sys.stderr, flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=120)
        except (EngineError, BrokenPipeError, subprocess.TimeoutExpired) as e:
            print(f"long_copy: {e or type(e).__name__}; see {out / 'engine.log'}", file=sys.stderr)
            return 2
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    print("\n".join(report(load(rows))))
    return 0


# ------------------------------------------------------------------ the figures
def right(want: list[int], got: list[int]) -> int:
    """The tokens before the first wrong one."""
    return next((i for i, w in enumerate(want) if i >= len(got) or got[i] != w), len(want))


def similarity(want: list[int], got: list[int]) -> float:
    if want == got:
        return 1.0
    row = list(range(len(got) + 1))
    for i, w in enumerate(want, 1):
        diagonal, row[0] = row[0], i
        for j, g in enumerate(got, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (w != g))
    return 1.0 - row[-1] / max(len(want), len(got))


def interval(pairs: list[tuple[float, float]]) -> tuple[float, float, float]:
    """sum / count over (sum, count) pairs, a pair a passage, and its 95% interval."""
    rng = random.Random(0)

    def ratio(p: list[tuple[float, float]]) -> float:
        n = sum(c for _, c in p)
        return sum(s for s, _ in p) / n if n else 0.0

    draws = sorted(ratio(rng.choices(pairs, k=len(pairs))) for _ in range(DRAWS))
    return ratio(pairs), draws[DRAWS // 40], draws[DRAWS - 1 - DRAWS // 40]


def load(path: str | Path) -> dict[tuple[int, int], dict]:
    rows = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            key = r["context"], r["passage"]
            if key in rows:
                raise ValueError(f"{path}: passage {key[1]} of context {key[0]} twice")
            r["right"] = right(r["want"], r["got"])
            rows[key] = r
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def groups(rows: dict) -> list[tuple[str, list]]:
    """The keys of each context's passages, all of them and by kind."""
    out = []
    for context in sorted({c for c, _ in rows}):
        keys = sorted(k for k in rows if k[0] == context)
        out.append((f"{context:8d} all   ", keys))
        for kind in ("single", "twin"):
            if some := [k for k in keys if rows[k]["kind"] == kind]:
                out.append((f"{context:8d} {kind:6s}", some))
    return out


def report(rows: dict) -> list[str]:
    out = [" context kind    passages  clean  slips/100 [95%]          similarity  NLL/token [95%]"]
    for name, keys in groups(rows):
        picked = [rows[k] for k in keys]
        slipped = [r["right"] < len(r["want"]) for r in picked]
        written = sum(r["right"] + s for r, s in zip(picked, slipped))
        if any(slipped):
            slips = "%.3f [%.3f, %.3f]" % interval([(100 * s, r["right"] + s) for r, s in zip(picked, slipped)])
        else:
            slips = f"0 (< {300 / written:.3f})"
        nll = interval([(-sum(r["lp"][:r["right"]]), r["right"]) for r in picked])
        close = sum(similarity(r["want"], r["got"]) for r in picked) / len(picked)
        out.append(f"{name}  {len(picked):8d}  {len(picked) - sum(slipped):5d}  {slips:23s}  {close:10.4f}  "
                   f"{nll[0]:.5f} [{nll[1]:.5f}, {nll[2]:.5f}]")
    return out


def diff(a: dict, b: dict) -> list[str]:
    if a.keys() != b.keys() or any(a[k][f] != b[k][f] for k in a for f in ("text", "want", "depth")):
        raise ValueError("the two files hold different prompts: same model, text and numbers in both runs")
    out = [" context kind    passages  same tokens  clean: both  first only  second only  neither  NLL/token, second - first [95%]"]
    for name, keys in groups(a):
        clean = [tuple(r[k]["right"] == len(r[k]["want"]) for r in (a, b)) for k in keys]
        pairs = []
        for k in keys:   # over the tokens both runs wrote after the same ones
            n = min(a[k]["right"], b[k]["right"])
            pairs.append((sum(a[k]["lp"][:n]) - sum(b[k]["lp"][:n]), n))
        out.append(f"{name}  {len(keys):8d}  {sum(a[k]['got'] == b[k]['got'] for k in keys):11d}  {clean.count((True, True)):11d}  "
                   f"{clean.count((True, False)):10d}  {clean.count((False, True)):11d}  {clean.count((False, False)):7d}  "
                   "%+.6f [%+.6f, %+.6f]" % interval(pairs))
    return out


def main() -> int:
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", metavar="ROWS")
    ap.add_argument("--diff", nargs=2, metavar="ROWS")
    ap.add_argument("--model")
    ap.add_argument("--text", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--context", default="32768,131072")
    ap.add_argument("--passages", type=int, default=24)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine-bin", default=str(ENGINE_BIN))
    a = ap.parse_args(argv)
    try:
        if a.report:
            print("\n".join(report(load(a.report))))
            return 0
        if a.diff:
            print("\n".join(diff(load(a.diff[0]), load(a.diff[1]))))
            return 0
        if not (a.model and a.text and a.out):
            ap.error("a run needs --model, --text and --out")
        if a.passages < 1 or a.length < 1:
            ap.error("--passages and --length: at least 1")
        return run(a, extra)
    except (OSError, ValueError) as e:
        print(f"long_copy: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
