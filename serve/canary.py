"""The start-up canary (`--start-canary`): after each load of the weights the server reads a fixed text greedily and
hashes the picks with their log probabilities as the engine prints them. The hash must equal the one the same engine
binary and engine command line read from this model file before; a start with no hash recorded for them records it,
in the model's cache folder (`canary.json`). A different hash stops the load: the file, a card, the link between the
cards or the driver no longer computes what it did."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

TEXT = "The quick brown fox jumps over the lazy dog. Then the fox"
PICKS = 8
TOP = 20                                            # the engine's most alternatives a pick


def key(engine_bin: str, args: list[str]) -> str:
    """The engine binary's bytes and its command line: what the picks may depend on beside the model file."""
    h = hashlib.sha256()
    with open(engine_bin, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    for a in args:
        h.update(b"\0" + str(a).encode())
    return h.hexdigest()


def digest(picks) -> str:
    """The picks (ids, each with its P line when the engine sent one) as the engine printed them."""
    h = hashlib.sha256()
    for t in picks:
        line = str(int(t))
        lp = getattr(t, "lp", None)
        if lp is not None:
            line += f" {lp[0]:.6f}" + "".join(f" {i}:{v:.6f}" for i, v in lp[1])
        h.update(line.encode() + b"\n")
    return h.hexdigest()


def check(path: Path, k: str, d: str) -> str | None:
    """None when `d` is the hash recorded for `k`, or none is (then `d` is recorded); else why the load stops."""
    try:
        seen = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        seen = {}
    if not isinstance(seen, dict):
        seen = {}
    if k in seen:
        if seen[k] == d:
            return None
        return (f"the start-up canary read {d[:16]} where this engine binary and command line read {str(seen[k])[:16]} "
                f"from this model file before: the file, a card, the link between the cards or the driver changed "
                f"(remove {path} when the change is meant)")
    seen[k] = d
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(seen, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return None
