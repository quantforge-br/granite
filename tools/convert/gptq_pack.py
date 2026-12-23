"""Replace a pack's routed experts, and its output head, with an int4 checkpoint's: the checkpoint's values exactly.

    python3 tools/convert/gptq_pack.py --pack IN.granite --checkpoint GPTQ_DIR --out OUT.granite [--name NAME] [--force]

GPTQ_DIR holds config.json (`quantization_config`: bits 4, group_size 32, sym, no act-order; GPTQ's own or AutoRound's
with the `auto_round:auto_gptq` packing) and safetensors files with
`...layers.L.mlp.experts.E.{gate,up,down}_proj.{qweight,scales,qzeros,g_idx}` and `lm_head.{qweight,scales,qzeros,g_idx}`:
int32 codes eight to a word along the input, fp16 scales of 32 inputs (of either sign), one zero point that symmetric
quantization fixes at 8. The drafter's experts (`mtp.*`) are left out. A group's 32 codes and its scale stand for
(q - 8) * scale, and both forms written here keep them as they are, so nothing is rounded:
  - each expert becomes a blob of its gate rows, up rows and down rows as Q4_0 blocks (18 bytes per 32 values), with no
    scale tail; `experts.layout` names type 2 for all three;
  - the head becomes section `head_i4` in place of `head_i8`: the codes with the rows in blocks of 32,
    [out / 32][in / 32][32 rows][16 bytes] (a Q4_0 block's code bytes: value k in byte k's low nibble, value k + 16 in its
    high), then the fp16 scales [out / 32][in / 32][32]; `meta.head_i4` maps it. A checkpoint of experts alone leaves IN's
    head as it is.

Every other section of IN is copied byte for byte and checked against the SHA-256 in IN's table; `meta` gets the new
name (when given) and a record of where the experts and the head came from. OUT is written beside itself as OUT.partial
and renamed when complete. Needs numpy.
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

Q4_0 = 2
EXPERT = re.compile(r"^(?!mtp\.)(?:.*\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(qweight|scales|qzeros|g_idx)$")
HEAD = re.compile(r"^(?:.*\.)?lm_head\.(qweight|scales|qzeros|g_idx)$")
LAYOUT_HEAD = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n}, total {total}); Q4_0 blobs, no tail\n"
CHUNK = 16384   # output rows unpacked at a time


def die(msg: str) -> NoReturn:
    raise SystemExit(f"gptq_pack: {msg}")


class Gptq:
    """The checkpoint's expert and head tensors: (module, part) -> (path, absolute offset, dtype, shape, bytes, name),
    a module being (layer, expert, proj) or ("lm_head",)."""

    def __init__(self, d: Path):
        cfg = d / "config.json"
        if not cfg.is_file():
            die(f"{cfg} not found")
        self.config_sha256 = hashlib.sha256(cfg.read_bytes()).hexdigest()
        q = json.loads(cfg.read_text(encoding="utf-8")).get("quantization_config") or {}
        method = q.get("quant_method", q.get("method"))
        want = {"bits": 4, "group_size": 32, "sym": True}
        if method == "auto-round":   # it has no act-order; a module may have settings of its own
            want |= {"data_type": "int", "packing_format": "auto_round:auto_gptq"}
            own = [k for k in q.get("extra_config") or {} if ".mlp.experts." in k or k.endswith("lm_head")]
            if own:
                die(f"{cfg}: {own[0]} has settings of its own")
        else:
            want["desc_act"] = False
        bad = {k: q.get(k) for k, v in want.items() if q.get(k) != v}
        if bad or method not in ("gptq", "auto-round"):
            die(f"{cfg}: quantization_config is not int4 GPTQ or AutoRound, symmetric, group 32 without act-order "
                f"({bad or method})")
        self.method = {"gptq": "GPTQ", "auto-round": "AutoRound"}[method]
        # GPTQ's v1 checkpoints store the zero point minus one
        self.zero_stored = 7 if q.get("checkpoint_format", "gptq") == "gptq" else 8
        self.t: dict[tuple, tuple] = {}
        for p in sorted(d.glob("*.safetensors")):
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                m, h = EXPERT.match(k), HEAD.match(k)
                if not (m or h):
                    continue
                key = ((int(m[1]), int(m[2]), m[3]), m[4]) if m else (("lm_head",), h[1])
                if key in self.t:
                    die(f"{p.name}: duplicate tensor {k}")
                a, b = v["data_offsets"]
                self.t[key] = (p, base + a, v["dtype"], list(v["shape"]), b - a, k)

    @staticmethod
    def label(module: tuple) -> str:
        return "lm_head" if module == ("lm_head",) else f"layers.{module[0]}.mlp.experts.{module[1]}.{module[2]}_proj"

    def has(self, module: tuple) -> bool:
        return any((module, part) in self.t for part in ("qweight", "scales", "qzeros"))

    def tensor(self, module: tuple, part: str, dtype: str, shape) -> np.ndarray:
        if (module, part) not in self.t:
            die(f"the checkpoint has no {self.label(module)}.{part}")
        p, off, dt, sh, n, name = self.t[(module, part)]
        if dt != dtype or sh != list(shape):
            die(f"{name} is {dt} {sh}, expected {dtype} {list(shape)}")
        return np.fromfile(p, dtype=np.uint8, count=n, offset=off)

    def groups(self, module: tuple, n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
        """The matrix's n_out rows of n_in values as (code bytes [n_out, n_in / 32, 16]: a group's value k in byte k's
        low nibble and value k + 16 in its high, as a Q4_0 block holds them; fp16 scales [n_out, n_in / 32] as uint16)."""
        what = self.label(module)
        qw = self.tensor(module, "qweight", "I32", (n_in // 8, n_out)).view("<u4").reshape(n_in // 8, n_out)
        sc = self.tensor(module, "scales", "F16", (n_in // 32, n_out)).view("<u2").reshape(n_in // 32, n_out)
        qz = self.tensor(module, "qzeros", "I32", (n_in // 32, n_out // 8)).view("<u4")
        if (module, "g_idx") in self.t:
            g = self.tensor(module, "g_idx", "I32", (n_in,)).view("<i4")
            if not np.array_equal(g, np.arange(n_in, dtype=np.int32) // 32):
                die(f"{what}: g_idx is not the plain groups of 32")
        zeros = (qz[:, None] >> (4 * np.arange(8, dtype=np.uint32))[None, :]) & 15
        if np.any(zeros != self.zero_stored):
            die(f"{what}: a zero point is not the symmetric one")
        codes = np.empty((n_out, n_in // 32, 16), np.uint8)
        shifts = (4 * np.arange(8, dtype=np.uint32))[None, :, None]
        for r0 in range(0, n_out, CHUNK):
            r1 = min(n_out, r0 + CHUNK)
            q = ((qw[:, None, r0:r1] >> shifts) & 15).astype(np.uint8)   # input i = 8 * word + nibble
            q = q.reshape(n_in, r1 - r0).T.reshape(r1 - r0, n_in // 32, 32)
            codes[r0:r1] = q[:, :, :16] | (q[:, :, 16:] << 4)
        return codes, np.ascontiguousarray(sc.T)

    def q4_0_rows(self, layer: int, expert: int, proj: str, n_in: int, n_out: int) -> bytes:
        """An expert matrix's n_out rows of n_in values as Q4_0 blocks."""
        codes, sc = self.groups((layer, expert, proj), n_in, n_out)
        blocks = np.empty((n_out, n_in // 32, 18), np.uint8)
        blocks[:, :, :2] = sc.view(np.uint8).reshape(n_out, n_in // 32, 2)
        blocks[:, :, 2:] = codes
        return blocks.tobytes()

    def head_i4(self, n_in: int, n_out: int) -> bytes:
        """The head as section head_i4: the codes with the rows in blocks of 32, then the scales the same way."""
        codes, sc = self.groups(("lm_head",), n_in, n_out)
        nb = n_in // 32
        return (np.ascontiguousarray(codes.reshape(n_out // 32, 32, nb, 16).transpose(0, 2, 1, 3)).tobytes() +
                np.ascontiguousarray(sc.reshape(n_out // 32, 32, nb).transpose(0, 2, 1)).tobytes())


def geometry(meta: dict) -> tuple[int, int, int, int]:
    """(layers, experts, n_embd, n_ff) from the pack's GGUF keys."""
    kv = meta.get("gguf_kv", {})
    arch = kv.get("general.architecture")
    try:
        n_layers, n_expert, n_embd, n_ff = (int(kv[f"{arch}.{k}"]) for k in (
            "block_count", "expert_count", "embedding_length", "expert_feed_forward_length"))
    except (KeyError, TypeError, ValueError):
        raise S.ConvertError(f"meta: the pack's {arch} keys do not give its expert geometry") from None
    return n_layers, n_expert, n_embd, n_ff


def convert(pack: Path, ckpt: Path, out: Path, name: str | None) -> None:
    src = ModelFile(str(pack))
    for need in ("meta", "experts", "experts.layout"):
        if need not in src.sections:
            die(f"{pack}: no {need} section")
    meta_raw = src.read("meta")
    if hashlib.sha256(meta_raw).digest() != src.sections["meta"][2]:
        die(f"section meta: its bytes do not match the SHA-256 in {pack}'s table")
    meta = json.loads(meta_raw)
    n_layers, n_expert, n_embd, n_ff = geometry(meta)
    if n_embd % 32 or n_ff % 32:
        die(f"experts of {n_embd} x {n_ff} are not whole Q4_0 blocks")
    heads = [sec for sec in ("head_i8", "head_i4") if sec in src.sections]
    if len(heads) != 1 or not isinstance(meta.get(heads[0]), dict):
        die(f"{pack}: not one head section (head_i8 or head_i4) with its meta")
    old_head = meta[heads[0]]
    v_in, v_out = int(old_head.get("in", 0)), int(old_head.get("out", 0))
    if v_in != n_embd or v_out <= 0 or v_out % 32:
        die(f"meta.{heads[0]}: a head of {v_out} x {v_in}, not rows of {n_embd} in blocks of 32")
    g = Gptq(ckpt)
    new_head = g.has(("lm_head",))
    blob = 3 * n_embd * n_ff // 32 * 18
    old_layout = src.read("experts.layout").decode()
    layout = LAYOUT_HEAD.format(n=n_expert, total=n_layers * n_expert * blob)
    layout += "".join(f"{l} {Q4_0} {Q4_0} {l * n_expert * blob} {blob}\n" for l in range(n_layers))

    old_experts = meta.get("checkpoint", {}).get("experts")
    if name:
        meta["name"] = name
    meta.setdefault("checkpoint", {})["experts"] = {
        "format": "q4_0",
        "source": f"{'/'.join(ckpt.resolve().parts[-2:])}: {g.method} int4, symmetric, group 32 (qweight, scales, qzeros); config.json "
                  f"SHA-256 {g.config_sha256}",
        "repack": "each group's 32 codes and fp16 scale moved into a Q4_0 block unchanged, (q - 8) * scale: the "
                  "checkpoint's values exactly",
        "tool": "tools/convert/gptq_pack.py",
        "replaced": {"pack": pack.name, "layout": old_layout.splitlines()[0] if old_layout else "",
                     "format": old_experts.get("format") if isinstance(old_experts, dict) else None},
    }
    if new_head:
        del meta[heads[0]]
        head_codes = v_out * v_in // 2
        meta["head_i4"] = {
            "section": "head_i4", "bytes": head_codes + v_out * (v_in // 32) * 2, "in": v_in, "out": v_out, "group": 32,
            "scales_offset": head_codes, "scale": "fp16",
            "codes": "int4 [out / 32][in / 32][32 rows][16 bytes], a Q4_0 block's code bytes (value k in byte k's low nibble, "
                     "value k + 16 in its high); code q stands for (q - 8) * the group's scale",
            "scales": "fp16 [out / 32][in / 32][32]",
            "from": f"the checkpoint's {g.method} lm_head (qweight, scales, qzeros), unchanged"}
        meta["checkpoint"]["head"] = {
            "format": "i4",
            "source": meta["checkpoint"]["experts"]["source"],
            "repack": "each group's 32 codes and fp16 scale moved unchanged, (q - 8) * scale: the checkpoint's values exactly",
            "tool": "tools/convert/gptq_pack.py",
            "replaced": {"section": heads[0], "from": old_head.get("from")},
        }
    new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def experts():
        t0 = time.time()
        for l in range(n_layers):
            for e in range(n_expert):
                yield b"".join((g.q4_0_rows(l, e, "gate", n_embd, n_ff), g.q4_0_rows(l, e, "up", n_embd, n_ff),
                                g.q4_0_rows(l, e, "down", n_ff, n_embd)))
            print(f"  experts layer {l:>3} {time.time() - t0:7.1f} s", flush=True)

    partial = Path(str(out) + ".partial")
    partial.unlink(missing_ok=True)
    w = ModelWriter(str(partial))
    t0 = time.time()
    ok = False
    try:
        for sec, (off, size, digest) in src.sections.items():
            if sec == "meta":
                w.add_bytes(sec, new_meta)
            elif sec == "experts.layout":
                w.add_bytes(sec, layout.encode())
            elif sec == "experts":
                if w.add_chunks(sec, experts()) != n_layers * n_expert * blob:
                    die("experts: wrote the wrong number of bytes")
            elif sec == heads[0] and new_head:
                sec = "head_i4"
                data = g.head_i4(v_in, v_out)
                if len(data) != meta["head_i4"]["bytes"]:
                    die("head_i4: the wrong number of bytes")
                w.add_bytes(sec, data)
            else:
                w.add_file(sec, str(pack), off, size)
                if w.entries[-1][3] != digest:
                    die(f"section {sec}: its bytes do not match the SHA-256 in {pack}'s table")
            print(f"  {sec:<44} {w.entries[-1][2] / (1 << 30):9.3f} GiB", flush=True)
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
    ap.add_argument("--pack", required=True, help="the .granite pack to take the other sections from (read only)")
    ap.add_argument("--checkpoint", required=True, metavar="DIR", help="the int4 checkpoint")
    ap.add_argument("--out", required=True, help="the .granite pack to write")
    ap.add_argument("--name", help="the new pack's name (default: IN's)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()
    pack, ckpt, out = Path(a.pack), Path(a.checkpoint), Path(a.out)
    if not pack.is_file():
        die(f"missing input: {pack}")
    if out.exists() and out.resolve() == pack.resolve():
        die("--out must be another file than --pack")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        convert(pack, ckpt, out, a.name)
    except S.ConvertError as e:
        die(str(e))


if __name__ == "__main__":
    main()
