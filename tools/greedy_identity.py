"""Do two engine builds produce the same greedy tokens?

    python3 tools/greedy_identity.py REF_BIN NEW_BIN --model FILE.granite [--fixtures DIR] [--tokens N] [-- ENGINE ARGS...]

Each binary runs as `--serve` with BASE plus any flags after `--` (which replace BASE values). The bench fixtures'
prompts (conv, struct, prose: comma-separated token ids per line) run at temperature 0 and every token is compared.
A drafter in the pack drafts at its own window; one in a file of its own is off without `-- --drafter FILE`.
Pin the main card's tier (`-- --expert-cache N`) when the builds' VRAM use differs, since auto-sized tiers change
rounding.

Prints "GREEDY IDENTICAL" (exit 0) or "GREEDY DIFFERS" with the first difference (exit 1); exit 2 when an engine fails.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from engine_process import Engine, EngineError, set_args  # noqa: E402

PROMPTS = ("conv", "struct", "prose")
# flags after `--` replace these
BASE = ["--max-context", "8192"]


def run(label: str, engine_bin: str, args: list[str], prompts: list[str], tokens: int, logs: Path) -> list[list[int]] | None:
    """One engine session over the prompts: the generated ids of each, or None when the engine failed."""
    out: list[list[int]] = []
    try:
        with open(logs / f"{label}.err", "w") as err, Engine([engine_bin, "--serve", *args], err) as eng:
            for ids in prompts:
                eng.send(f"GEN {tokens} temperature=0 {ids}")
                got: list[int] = []
                while not (line := eng.read()).startswith("DONE"):
                    if line.startswith("T "):
                        got.append(int(line.split()[1]))
                    elif line.startswith("ERR"):
                        print(f"{label}: {line.strip()}", file=sys.stderr)
                        return None
                out.append(got)
            eng.quit()
    except EngineError:
        return None
    return out


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixtures", default=str(HERE.parent / "data" / "bench"))
    ap.add_argument("--tokens", type=int, default=300)
    a = ap.parse_args(argv)

    prompts = []
    for name in PROMPTS:
        path = Path(a.fixtures) / f"{name}.ids"
        if not path.is_file():
            print(f"greedy_identity: {path} is missing", file=sys.stderr)
            return 2
        prompts.append(path.read_text().strip())
    args = set_args(["--model", a.model, *BASE], extra)

    logs = Path(tempfile.mkdtemp(prefix="greedy-identity-"))
    results = {}
    for label, engine_bin in (("ref", a.ref), ("new", a.new)):
        r = run(label, engine_bin, args, prompts, a.tokens, logs)
        if r is None:
            tail = (logs / f"{label}.err").read_text().strip().splitlines()[-5:]
            print(f"greedy_identity: the {label} engine failed (logs: {logs})", *tail, sep="\n  ", file=sys.stderr)
            return 2
        print(f"{label}: {sum(map(len, r))} tokens, {len(r)} requests")
        results[label] = r

    for name, ref, new in zip(PROMPTS, results["ref"], results["new"]):
        if ref != new:
            i = next((k for k, (x, y) in enumerate(zip(ref, new)) if x != y), min(len(ref), len(new)))
            print(f"GREEDY DIFFERS: {name}, token {i}: ref {ref[i:i + 5]} new {new[i:i + 5]} (logs: {logs})")
            return 1
    print("GREEDY IDENTICAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
