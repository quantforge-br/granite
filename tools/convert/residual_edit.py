"""Write a Qwen4 pack again with a residual edit: section `residual_edit`, each edited layer's projector basis, mapped by
`meta.residual_edit`.

    python3 tools/convert/residual_edit.py --pack IN.granite --edit EDIT.safetensors --out OUT.granite [--name NAME] [--force]

EDIT holds a weight edit W' = W - s B B^T W on the output dimension as `<weight>.B` (F32 [n_embd, 2]) and `<weight>.s`
(F32 [1]) per edited weight, the form of OpenUncensored's `edit.safetensors`. On the output y = W x of the weight it is
the map y - s (y B) B^T. The engine applies that map to a layer's two block outputs, its mixer's and its feed-forward's,
before a hyper-connection takes them, so an edited layer must give every weight that writes them the same B and s, bit
for bit: the mixer's output projection (`linear_attn.out_proj.weight` or `self_attn.o_proj.weight`), the routed experts'
down projection (`mlp.experts.down_proj`) and the shared expert's (`mlp.shared_expert.down_proj.weight`). An edit of any
other weight, a layer with only some of its writers edited or with two bases, and a basis of another rank are refused.

The section holds the bases in layer order, F32 [n_embd][2] each, row-major. Every section of IN is copied byte for byte
and checked against the SHA-256 in IN's table; `meta` gets the new name (when given) and `residual_edit`. OUT is written
beside itself as OUT.partial and renamed when complete. Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import NoReturn

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file
from model_file import ModelFile, ModelWriter  # noqa: E402
import model_sections as S  # noqa: E402

RANK = 2   # the engine's kEditRank
EDIT = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(.+)\.(B|s)$")
MIXER = ("linear_attn.out_proj.weight", "self_attn.o_proj.weight")
FFN = ("mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight")


def die(msg: str) -> NoReturn:
    raise SystemExit(f"residual_edit: {msg}")


def read_edit(path: Path, n_embd: int) -> dict[int, tuple[bytes, float]]:
    """layer -> (its basis, F32 [n_embd][2] bytes, and its scale), checked to be one edit of all the layer's writers."""
    head, base = S.read_safetensors_header(path)
    parts: dict[int, dict[str, dict[str, bytes]]] = {}
    with open(path, "rb") as f:
        for k, v in head.items():
            if k == "__metadata__":
                continue
            m = EDIT.match(k)
            if not m:
                die(f"{path.name}: {k} is not a layer's <weight>.B or <weight>.s")
            layer, weight, part = int(m[1]), m[2], m[3]
            if weight not in MIXER + FFN:
                die(f"{path.name}: {k} edits {weight}, which does not write a block output")
            want = [n_embd, RANK] if part == "B" else [1]
            if v["dtype"] != "F32" or list(v["shape"]) != want:
                die(f"{path.name}: {k} is {v['dtype']} {v['shape']}, not F32 {want}")
            a, b = v["data_offsets"]
            f.seek(base + a)
            parts.setdefault(layer, {}).setdefault(weight, {})[part] = f.read(b - a)
    out = {}
    for layer, ws in sorted(parts.items()):
        mixers = [w for w in MIXER if w in ws]
        if len(mixers) != 1 or any(w not in ws for w in FFN) or any(set(p) != {"B", "s"} for p in ws.values()):
            die(f"layer {layer}: the edit does not take its mixer's output projection and both down projections, each "
                f"with B and s ({sorted(ws)})")
        forms = {(p["B"], p["s"]) for p in ws.values()}
        if len(forms) != 1:
            die(f"layer {layer}: its writers' edits differ; the engine applies one to the layer's block outputs")
        basis, scale = forms.pop()
        s = float(np.frombuffer(scale, np.float32)[0])
        if not np.isfinite(s) or not np.all(np.isfinite(np.frombuffer(basis, np.float32))):
            die(f"layer {layer}: a scale or basis value that is not finite")
        out[layer] = (basis, s)
    if not out:
        die(f"{path.name}: no edit")
    return out


def convert(pack: Path, edit: Path, out: Path, name: str | None) -> None:
    src = ModelFile(str(pack))
    if "meta" not in src.sections:
        die(f"{pack}: no meta section")
    if "residual_edit" in src.sections:
        die(f"{pack}: already has a residual_edit section")
    meta_raw = src.read("meta")
    if hashlib.sha256(meta_raw).digest() != src.sections["meta"][2]:
        die(f"section meta: its bytes do not match the SHA-256 in {pack}'s table")
    meta = json.loads(meta_raw)
    kv = meta.get("gguf_kv", {})
    arch = kv.get("general.architecture")
    try:
        n_layers, n_embd = int(kv[f"{arch}.block_count"]), int(kv[f"{arch}.embedding_length"])
    except (KeyError, TypeError, ValueError):
        die(f"meta: the pack's {arch} keys do not give its layers and width")
    edits = read_edit(edit, n_embd)
    if max(edits) >= n_layers:
        die(f"the edit takes layer {max(edits)}; the pack has {n_layers}")
    bytes_a_layer = n_embd * RANK * 4
    if name:
        meta["name"] = name
    meta["residual_edit"] = {
        "section": "residual_edit", "rank": RANK,
        "layers": [{"layer": l, "scale": s, "offset": i * bytes_a_layer} for i, (l, (_, s)) in enumerate(edits.items())],
        "basis": f"F32 [n_embd][{RANK}] a layer, row-major, in layer order",
        "rule": "each block output y of a listed layer, its mixer's and its feed-forward's, becomes y - scale (y B) B^T "
                "before a hyper-connection takes it",
        "source": f"{edit.name}: SHA-256 {hashlib.sha256(edit.read_bytes()).hexdigest()}; the weight edit "
                  "W - s B B^T W its writers share",
        "tool": "tools/convert/residual_edit.py",
    }
    new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    partial = Path(str(out) + ".partial")
    partial.unlink(missing_ok=True)
    w = ModelWriter(str(partial))
    t0 = time.time()
    ok = False
    try:
        for sec, (off, size, digest) in src.sections.items():
            if sec == "meta":
                w.add_bytes(sec, new_meta)
            else:
                w.add_file(sec, str(pack), off, size)
                if w.entries[-1][3] != digest:
                    die(f"section {sec}: its bytes do not match the SHA-256 in {pack}'s table")
            print(f"  {sec:<44} {w.entries[-1][2] / (1 << 30):9.3f} GiB", flush=True)
        w.add_bytes("residual_edit", b"".join(b for b, _ in edits.values()))
        print(f"  {'residual_edit':<44} {len(edits)} layers", flush=True)
        w.close()
        ok = True
    finally:
        if not ok:
            w.f.close()
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(w.entries)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - t0:.1f} s -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="the .granite pack to edit (read only)")
    ap.add_argument("--edit", required=True, help="the weight edit, <weight>.B and <weight>.s per edited weight")
    ap.add_argument("--out", required=True, help="the .granite pack to write")
    ap.add_argument("--name", help="the new pack's name (default: IN's)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()
    pack, edit, out = Path(a.pack), Path(a.edit), Path(a.out)
    for p in (pack, edit):
        if not p.is_file():
            die(f"missing input: {p}")
    if out.exists() and out.resolve() == pack.resolve():
        die("--out must be another file than --pack")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        convert(pack, edit, out, a.name)
    except S.ConvertError as e:
        die(str(e))


if __name__ == "__main__":
    main()
