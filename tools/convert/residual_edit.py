"""Write a Qwen4 pack again with a residual edit: section `residual_edit`, each edited layer's projector basis, mapped by
`meta.residual_edit`.

    python3 tools/convert/residual_edit.py --pack IN.granite --edit EDIT.safetensors --out OUT.granite [--name NAME] [--force]

EDIT holds a weight edit W' = W - s B B^T W on the output dimension as `<weight>.B` (F32 [n_embd, 2]) and `<weight>.s`
(F32 [1]) per edited weight, the form of OpenUncensored's `edit.safetensors`. On the output y = W x of the weight it is
the map y - s (y B) B^T. The engine applies that map to a layer's two block outputs, its mixer's and its feed-forward's,
before a hyper-connection takes them, so an edited layer must give every weight that writes them the same B and s, bit
for bit: the mixer's output projection (`linear_attn.out_proj.weight` or `self_attn.o_proj.weight`), the routed experts'
down projection (`mlp.experts.down_proj`) and the shared expert's (`mlp.shared_expert.down_proj.weight`). An edit of any
other weight or of layer 0 is refused. Each basis must be orthonormal and each scale in [0, 2]. A zero scale leaves its
layer out. If all scales are zero, use the input pack.

The section holds the bases in layer order, F32 [n_embd][2] each, row-major. Every section of IN is copied byte for byte
and checked against the SHA-256 in IN's table; `meta` gets the new name (when given) and `residual_edit`. OUT is written
in a private temporary directory beside the destination and published when complete. Neither input can be the output,
even with --force. Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import NoReturn

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # for model_file
from model_file import ModelFile, ModelWriter  # noqa: E402

# The engine's Qwen4-35B-A3B geometry and external edit limit.
LAYERS, WIDTH, RANK = 40, 2048, 2
MAX_BYTES = 4 << 20
EDIT = re.compile(r"([0-9]{1,9})\.(.+)\.(B|s)")
MIXER = ("linear_attn.out_proj.weight", "self_attn.o_proj.weight")
FFN = ("mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight")


def die(msg: str) -> NoReturn:
    raise SystemExit(f"residual_edit: {msg}")


def unique_object(fields: list) -> dict:
    obj = dict(fields)
    if len(obj) != len(fields):
        die("duplicate JSON key")
    return obj


def read_edit(data: bytes) -> dict[int, tuple[bytes, float]]:
    """Active layers in order, each with its shared basis bytes and scale."""
    if len(data) > MAX_BYTES:
        die("edit exceeds 4 MiB")
    base = 8 + int.from_bytes(data[:8], "little")
    if base > len(data):
        die("truncated safetensors header")
    try:
        head = json.loads(data[8:base].decode(), object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as e:
        die(f"bad safetensors header: {e}")
    if not isinstance(head, dict):
        die("expected a safetensors header object")
    payload = data[base:]
    parts: dict[int, dict[str, dict[str, bytes]]] = {}
    ranges = []
    for k, v in head.items():
        if k == "__metadata__":
            if not isinstance(v, dict) or not all(isinstance(x, str) for x in v.values()):
                die("expected string metadata")
            continue
        prefix, _, suffix = k.partition("layers.")
        m = EDIT.fullmatch(suffix)
        if not m or (prefix and not prefix.endswith(".")):
            die(f"{k} is not a layer's <weight>.B or <weight>.s")
        layer, weight, part = int(m[1]), m[2], m[3]
        if not 0 < layer < LAYERS:
            die(f"layer {layer}: expected layers 1 to {LAYERS - 1}")
        mixer = MIXER[1 if layer % 4 == 3 else 0]
        if weight not in (mixer, *FFN):
            die(f"{k} does not write a block output of layer {layer}")
        want = [WIDTH, RANK] if part == "B" else [1]
        if (not isinstance(v, dict) or v.get("dtype") != "F32" or v.get("shape") != want
                or any(type(d) is not int for d in v["shape"])):
            die(f"{k}: expected F32 {want}")
        offsets = v.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(o) is not int for o in offsets):
            die(f"{k}: invalid data offsets")
        a, b = offsets
        if not 0 <= a <= b <= len(payload) or b - a != (WIDTH * RANK if part == "B" else 1) * 4:
            die(f"{k}: invalid tensor extent")
        ranges.append((a, b))
        writer = parts.setdefault(layer, {}).setdefault(weight, {})
        if part in writer:
            die(f"{k}: duplicate writer tensor")
        writer[part] = payload[a:b]

    end = 0
    for a, b in sorted(ranges):
        if a != end:
            die("overlapping or missing tensor data")
        end = b
    if end != len(payload):
        die("trailing tensor data")
    if not parts:
        die("no edit")

    out = {}
    for layer, ws in sorted(parts.items()):
        if len(ws) != 3 or any(set(p) != {"B", "s"} for p in ws.values()):
            die(f"layer {layer}: expected B and s for its mixer and both down projections")
        forms = {(p["B"], p["s"]) for p in ws.values()}
        if len(forms) != 1:
            die(f"layer {layer}: its writers' edits differ; the engine applies one to the layer's block outputs")
        basis, scale = forms.pop()
        s = float(np.frombuffer(scale, "<f4")[0])
        if not 0 <= s <= 2:
            die(f"layer {layer}: expected a scale in [0, 2]")
        b = np.frombuffer(basis, "<f4").reshape(WIDTH, RANK).astype(np.float64)
        if not np.isfinite(b).all() or np.max(np.abs(b.T @ b - np.eye(RANK))) > 1e-4:
            die(f"layer {layer}: expected a finite orthonormal basis")
        if s:
            out[layer] = (basis, s)
    if not out:
        die("all scales are zero, use the input pack")
    return out


def check_output(pack: Path, edit: Path, out: Path, force: bool) -> None:
    if out.exists():
        if out.samefile(pack) or out.samefile(edit):
            die("--out must be a different file from --pack and --edit")
        if not out.is_file():
            die(f"{out} is not a regular file")
    if not force and (out.exists() or out.is_symlink()):
        die(f"{out} exists (use --force to overwrite)")


def convert(pack: Path, edit: Path, out: Path, name: str | None, *, force: bool = False) -> None:
    check_output(pack, edit, out, force)
    src = ModelFile(str(pack))
    if "meta" not in src.sections:
        die(f"{pack}: no meta section")
    if "residual_edit" in src.sections:
        die(f"{pack}: already has a residual_edit section")
    meta_raw = src.read("meta")
    if hashlib.sha256(meta_raw).digest() != src.sections["meta"][2]:
        die(f"section meta: its bytes do not match the SHA-256 in {pack}'s table")
    try:
        meta = json.loads(meta_raw, object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as e:
        die(f"bad pack metadata: {e}")
    kv = meta.get("gguf_kv") if isinstance(meta, dict) else None
    if not isinstance(kv, dict) or kv.get("general.architecture") != "qwen4exp":
        die("meta: expected a qwen4exp pack")
    layers = kv.get("qwen4exp.block_count")
    width = kv.get("qwen4exp.embedding_length")
    ple = kv.get("qwen4exp.ple.layers")
    if (type(layers) is not int or layers != LAYERS or type(width) is not int or width != WIDTH
            or ple != [1] or type(ple[0]) is not int):
        die("meta: expected Qwen4-35B-A3B geometry")
    if "residual_edit" in meta:
        die("meta: already has a residual edit")
    with edit.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    edits = read_edit(data)
    bytes_a_layer = WIDTH * RANK * 4
    if name:
        meta["name"] = name
    meta["residual_edit"] = {
        "section": "residual_edit", "rank": RANK,
        "layers": [{"layer": l, "scale": s, "offset": i * bytes_a_layer} for i, (l, (_, s)) in enumerate(edits.items())],
        "basis": f"F32 [n_embd][{RANK}] a layer, row-major, in layer order",
        "rule": "each block output y of a listed layer, its mixer's and its feed-forward's, becomes y - scale (y B) B^T "
                "before a hyper-connection takes it",
        "source": f"{edit.name}: SHA-256 {hashlib.sha256(data).hexdigest()}; the weight edit "
                  "W - s B B^T W its writers share",
        "tool": "tools/convert/residual_edit.py",
    }
    new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        partial = Path(tmp) / "pack"
        w = ModelWriter(str(partial))
        with w.f:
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
        if force:
            check_output(pack, edit, out, force)
            os.replace(partial, out)
        else:
            # Another conversion may have finished while the sections were being copied.
            try:
                os.link(partial, out)
            except FileExistsError:
                die(f"{out} exists (use --force to overwrite)")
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
    convert(pack, edit, out, a.name, force=a.force)


if __name__ == "__main__":
    main()
