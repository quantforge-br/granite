#!/usr/bin/env python3
"""Mean KL and top-1 agreement of a model's quality rows, by category, with 95% intervals.

  python3 tools/quality_rows.py REFERENCE.safetensors ROWS.tsv                    # one pack
  python3 tools/quality_rows.py REFERENCE.safetensors BASE.tsv CANDIDATE.tsv      # the candidate minus the base, row by row

The rows are mistral5_quality's: conversation, position, KL, NLL, same top-1. A conversation's category is its name in the
reference up to the dash. The intervals resample whole conversations, since a conversation's rows are not independent.
"""
from __future__ import annotations

import json
import random
import struct
import sys

DRAWS = 2000


def names(path: str) -> list[str]:
    with open(path, "rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        return json.loads(json.loads(f.read(size))["__metadata__"]["ids"])


def load(path: str) -> dict[tuple[int, int], tuple[float, int]]:
    rows = {}
    for line in open(path):
        conv, pos, kl, _, same = line.split("\t")
        key = int(conv), int(pos)
        if key in rows:
            raise ValueError(f"{path}: row {key} twice")
        rows[key] = (float(kl), int(same))
    return rows


def interval(sums: list[tuple[int, float]], rng: random.Random) -> tuple[float, float, float]:
    """The mean over all rows and its interval, from a (rows, sum) pair a conversation."""
    draws = []
    for _ in range(DRAWS):
        pick = rng.choices(sums, k=len(sums))
        draws.append(sum(s for _, s in pick) / sum(n for n, _ in pick))
    draws.sort()
    return sum(s for _, s in sums) / sum(n for n, _ in sums), draws[DRAWS // 40], draws[DRAWS - 1 - DRAWS // 40]


def table(ids: list[str], base: dict, cand: dict | None) -> list[str]:
    if cand is not None and base.keys() != cand.keys():
        raise ValueError("the two files hold different rows")
    per: dict[int, list[float]] = {}
    for key, (kl, same) in base.items():
        s = per.setdefault(key[0], [0, 0.0, 0.0])
        s[0] += 1
        s[1] += cand[key][0] - kl if cand else kl
        s[2] += cand[key][1] - same if cand else same
    groups = {"total": sorted(per)}
    for conv in sorted(per):
        groups.setdefault(ids[conv].split("-")[0], []).append(conv)
    sign = "+" if cand else ""
    out = ["category    rows  conversations  KL [95%]  same top-1 [95%]"]
    for name, convs in groups.items():
        rng = random.Random(0)
        kl = interval([(per[c][0], per[c][1]) for c in convs], rng)
        top = interval([(per[c][0], 100 * per[c][2]) for c in convs], rng)
        out.append(f"{name:10s} {sum(per[c][0] for c in convs):6d} {len(convs):4d}  {kl[0]:{sign}.5f} [{kl[1]:{sign}.5f}, {kl[2]:{sign}.5f}]  "
                   f"{top[0]:{sign}.2f} [{top[1]:{sign}.2f}, {top[2]:{sign}.2f}]")
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    print("\n".join(table(names(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3]) if len(sys.argv) == 4 else None)))
