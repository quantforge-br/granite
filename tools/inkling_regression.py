#!/usr/bin/env python3
"""Does a new build keep Inkling 2's bits and speed? The gate a change to shared code passes before it merges.

    python3 tools/inkling_regression.py REF_DIR NEW_DIR --model FILE.granite [--gpus 1,0] [--kld-base FILE]
                                        [--reps 2] [--tolerance 1.5] [--out DIR]

REF_DIR and NEW_DIR each hold a build's `granite` and `granite-bench` (REF_DIR: the commit the change starts from). The
steps, in order, each on the GPUs of --gpus (the first is the main card):
  1. greedy identity on the main card alone, then on both (tools/greedy_identity.py): every fixture token the same;
  2. the new build on both cards with --diag-tp-check over the decode fixtures: after every call the cards hold the
     same state;
  3. with --kld-base, the quality gate of both builds on both cards (tools/ppl_gate.py), compared row by row;
  4. an ABBA granite-bench of both builds on both cards (ref, new, new, ref; the decode fixtures and the 16k and 32k
     prefill): each test's mean over the new runs within --tolerance percent of the ref runs' mean, or above it.
Prints one PASS/FAIL line per step; exit 0 when all pass, 1 when one fails, 2 when an engine fails.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "data" / "bench" / "inkling2"   # the decode fixtures in its own tokens


def call(cmd: list[str], log: Path) -> tuple[int, str]:
    """Runs `cmd`, its output kept in `log`; the exit code and the output."""
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write_text(p.stdout)
    return p.returncode, p.stdout


def greedy(a, out: Path) -> bool:
    ok = True
    for label, gpus in (("one card", a.gpus.split(",")[0]), ("both cards", a.gpus)):
        rc, text = call([sys.executable, str(HERE / "greedy_identity.py"), str(a.ref / "granite"), str(a.new / "granite"),
                         "--model", a.model, "--fixtures", str(FIXTURES), "--", "--gpu", gpus],
                        out / f"greedy-{gpus.replace(',', '-')}.log")
        last = text.strip().splitlines()[-1] if text.strip() else "no output"
        print(f"{'PASS' if rc == 0 else 'FAIL'} greedy identity, {label}: {last}")
        if rc == 2:
            sys.exit(2)
        ok &= rc == 0
    return ok


def tp_check(a, out: Path) -> bool:
    logs = out / "tp-check"
    logs.mkdir(exist_ok=True)
    rc, _ = call([str(a.new / "granite-bench"), "--model", a.model, "--gpu", a.gpus, "-t", "conv,struct,prose", "--seed", "1",
                  "--logs", str(logs), "--", "--diag-tp-check"], out / "tp-check.log")
    text = "".join(p.read_text(errors="replace") for p in logs.glob("*") if p.is_file())
    held = [ln for ln in text.splitlines() if "diag-tp-check: the two cards held the same" in ln]
    bad = [ln for ln in text.splitlines() if "differ" in ln and "diag" in ln.lower()]
    ok = rc == 0 and bool(held) and not bad
    print(f"{'PASS' if ok else 'FAIL'} --diag-tp-check: {held[-1].split('diag-tp-check: ')[-1] if held else 'no check ran'}"
          + (f"; {bad[0]}" if bad else ""))
    return ok


def quality(a, out: Path) -> bool:
    rows = {}
    for label, d in (("ref", a.ref), ("new", a.new)):
        dst = out / f"quality-{label}"
        rc, _ = call([sys.executable, str(HERE / "ppl_gate.py"), "--model", a.model, "--base", a.kld_base, "--out", str(dst),
                      "--engine-bin", str(d / "granite"), "--gpu", a.gpus], out / f"quality-{label}.log")
        if rc != 0:
            print(f"FAIL quality gate: the {label} run failed (log {out / f'quality-{label}.log'})")
            return False
        rows[label] = dst / "rows.tsv"
    rc, text = call([sys.executable, str(HERE / "ppl_gate.py"), "--diff", str(rows["ref"]), str(rows["new"])], out / "quality-diff.log")
    last = text.strip().splitlines()[-1] if text.strip() else "no output"
    print(f"{'PASS' if rc == 0 else 'FAIL'} quality gate rows: {last}")
    return rc == 0


def bench(d: Path, a, out: Path, tag: str) -> tuple[dict[str, float], str]:
    log = out / f"bench-{tag}.json"
    p = subprocess.run([str(d / "granite-bench"), "--model", a.model, "--gpu", a.gpus, "-t", "conv,struct,prose",
                        "-p", "16384,32768", "-r", str(a.reps), "--seed", "1", "-o", "json"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    log.write_text(p.stdout)
    (out / f"bench-{tag}.err").write_text(p.stderr)
    if p.returncode != 0:
        print(f"FAIL bench {tag}: the engine failed (log {out / f'bench-{tag}.err'})")
        sys.exit(2)
    data = json.loads(p.stdout)
    return {s["test"]: s["tok_s_mean"] for s in data["summary"]}, data.get("power_limit", "?")


def abba(a, out: Path) -> bool:
    runs = {"ref": [], "new": []}
    power = "?"
    for i, label in enumerate(("ref", "new", "new", "ref")):
        r, power = bench(a.ref if label == "ref" else a.new, a, out, f"{i}-{label}")
        runs[label].append(r)
    ok = True
    for test in runs["ref"][0]:
        ref = sum(r[test] for r in runs["ref"]) / 2
        new = sum(r[test] for r in runs["new"]) / 2
        delta = 100.0 * (new - ref) / ref if ref > 0 else 0.0
        good = delta >= -a.tolerance
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} ABBA {test}: ref {ref:.1f} new {new:.1f} tok/s ({delta:+.2f}%, power {power})")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", default="1,0")
    ap.add_argument("--kld-base")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--tolerance", type=float, default=1.5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    for d in (a.ref, a.new):
        for b in ("granite", "granite-bench"):
            if not (d / b).is_file():
                print(f"inkling_regression: {d / b} is missing", file=sys.stderr)
                return 2
    out = a.out or Path(tempfile.mkdtemp(prefix="inkling-regression-"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"logs: {out}")
    ok = greedy(a, out)
    ok &= tp_check(a, out)
    if a.kld_base:
        ok &= quality(a, out)
    ok &= abba(a, out)
    print("INKLING REGRESSION PASS" if ok else "INKLING REGRESSION FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
