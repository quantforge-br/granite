"""Build a Qwen4 pack with ISTA-DASLab's original GSQ-RCO IQ3_S routed experts.

    python3 tools/convert/gsq_pack.py --base Qwen4-35B-A3B-NVFP4.basalt --gguf SHARD1.gguf --ngram NGRAM.gguf --out OUT.granite

The base supplies the dense weights, head, tokenizer and DFlash 2.
No expert is dequantized. Only the target's layers are read, excluding MTP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile  # noqa: E402
from migrations.pack_to_granite import new_meta, old_sections  # noqa: E402
from model_file import ModelWriter  # noqa: E402

# The two publishers' LFS hashes pin the model revision and the table of section hashes.
NGRAM = "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
BASE = "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"
SHARD = "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"


def plan(gguf, layers, experts, width, hidden):
    tensors = {t.name: t for t in gguf.tensors}
    offset, rows, spans = 0, [], []
    for layer in range(layers):
        group = []
        for proj in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{proj}_exps.weight"
            t = tensors.get(name)
            dims = [hidden, width] if proj == "down" else [width, hidden]
            if not t or t.shape != dims + [experts] or not t.expected_bytes():
                raise ValueError(f"missing or malformed {name}")
            group.append((gguf.data_start + t.offset, t.expected_bytes() // experts, t.type_id))
        if group[0][2] != group[1][2]:
            raise ValueError(f"layer {layer}: gate and up types differ")
        blob = sum(size for _, size, _ in group)
        rows.append(f"{layer} {group[0][2]} {group[2][2]} {offset} {blob}\n")
        spans.append(group)
        offset += blob * experts
    header = f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {experts}, total {offset})\n"
    return (header + "".join(rows)).encode(), spans, offset


def chunks(source, spans, experts):
    for group in spans:
        for e in range(experts):
            for start, size, _ in group:
                source.seek(start + e * size)
                data = source.read(size)
                if len(data) != size:
                    raise EOFError("short expert matrix")
                yield data


def convert(base: Path, gguf: Path, ngram: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    for path, expected in ((gguf, SHARD), (ngram, NGRAM), (base, BASE)):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"{path}: unexpected SHA-256")
    sections = old_sections(base)
    with base.open("rb") as f:
        off, size, _ = sections["meta"]
        f.seek(off)
        meta = json.loads(new_meta(f.read(size)))
    kv = meta["gguf_kv"]
    g = GGUFFile(gguf)
    if kv["general.architecture"] != "qwen4exp" or g.metadata["general.architecture"] != "qwen4exp":
        raise ValueError("expected qwen4exp")
    keys = ("block_count", "expert_count", "embedding_length", "expert_feed_forward_length")
    layers, experts, width, hidden = (kv["qwen4exp." + k] for k in keys)
    layout, spans, total = plan(g, layers, experts, width, hidden)
    table = GGUFFile(ngram)
    t, = table.tensors
    entry = meta["tensors"]["per_layer_token_embd.weight"]
    if t.name != "per_layer_token_embd.weight" or t.shape != entry["shape"] or t.type_name != "Q8_0":
        raise ValueError("wrong n-gram table")
    entry.update(type=t.type_name, type_id=t.type_id, bytes=t.expected_bytes())
    meta.setdefault("checkpoint", {})["ngram"] = {"source": ngram.name, "sha256": NGRAM}
    meta["name"] = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S"
    meta.setdefault("checkpoint", {})["experts"] = {
        "format": "gguf", "source": gguf.name, "sha256": SHARD, "base_sha256": BASE,
        "repack": "unmodified gate, up and down blocks per expert", "tool": "tools/convert/gsq_pack.py"}
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        w = ModelWriter(str(partial))
        with w.f, gguf.open("rb") as source:
            for sec, (off, size, digest) in sections.items():
                if sec == "meta":
                    w.add_bytes(sec, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
                elif sec == "gguf":
                    offsets = w.add_parts(sec, [(base, off, entry["offset"]),
                                                (ngram, table.data_start + t.offset, entry["bytes"])])
                    if offsets[1] != entry["offset"]:
                        raise ValueError("unaligned n-gram table")
                elif sec == "experts.layout":
                    w.add_bytes(sec, layout)
                elif sec == "experts":
                    if w.add_chunks(sec, chunks(source, spans, experts)) != total:
                        raise ValueError("wrong expert section size")
                else:
                    w.add_file(sec, str(base), off, size)
                    if w.entries[-1][3] != digest:
                        raise ValueError(f"{sec}: section hash mismatch")
                print(sec, w.entries[-1][2], flush=True)
            w.close()
        os.link(partial, out)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("base", "gguf", "ngram", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    a = ap.parse_args()
    convert(a.base, a.gguf, a.ngram, a.out)
