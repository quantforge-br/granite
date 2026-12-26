"""A DFlash 2 drafter of Nemotron Cascade 3 30B A3B (a DFlash2DraftModel checkpoint: config.json and model.safetensors,
BF16) as the drafter file the nemotron_h engine takes with --drafter.

    python3 tools/convert/nemotron_h_dflash2.py CHECKPOINT_DIR OUT.granite

The projections are rounded once from BF16 to Q8_0, as ggml rounds them, and written as the engine's products read them
(units32.py); the convolutions' kernels and the selector stay BF16, norms and base kernels are FP32. The drafter reads
the model's own token embedding and head, so the file holds neither. A card's share, `.0` or `.1`, is what it has of the
model's own layers:

  context.C              the key and the value head of every layer, layer after layer, for the context's rows
  blk.L.attn_in.C        a card's 16 query heads, then its key and its value head; blk.L.attn_out.C, its heads' columns
  blk.L.ffn_in.C         half of the gate's rows, then the same half of the up projection's; blk.L.ffn_out.C, their columns
  fc, blk.L.attn_conv, blk.L.ffn_conv, the norms and the selector are whole. k_norm holds every layer's

Needs numpy."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
import units32 as U  # noqa: E402
from checkpoint_nemotron_h import BF16, CARDS, F32, TYPE_NAME, UNITS, file_sha256  # noqa: E402
from model_file import ModelFile, ModelWriter, Stream  # noqa: E402

ARCH = "nemotron_h.dflash2"
FULL_WINDOW = 8192                                         # what a full_attention layer reads back
SIDES = 2                                                  # a convolution at a half's input and one at its output
TAPS = 2                                                   # a row and the one before it


class Checkpoint:
    """The tensors of a safetensors file, BF16 all of them."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(n))
        self.start, self.read = 8 + n, set()

    def get(self, name: str, *shape: int) -> np.ndarray:
        t = self.header.get(name)
        if t is None or t["dtype"] != "BF16" or t["shape"] != list(shape):
            raise S.ConvertError(f"{self.path}: {name} is {t and (t['dtype'], t['shape'])}, this drafter needs BF16 {list(shape)}")
        a, b = t["data_offsets"]
        if b - a != 2 * int(np.prod(shape)) or self.start + b > self.path.stat().st_size:
            raise S.ConvertError(f"{self.path}: {name} has no place in the file")
        self.read.add(name)
        return np.memmap(self.path, "<u2", "r", self.start + a, shape)

    def rest(self) -> list[str]:
        return sorted(set(self.header) - self.read - {"__metadata__"})


def geometry(cfg: dict) -> dict:
    """The drafter's sizes from its config.json; raises on what the engine does not run."""
    d, rope = cfg.get("dflash_config", {}), cfg.get("rope_parameters") or {}
    plain = {"hidden_act": ("silu",), "attention_bias": (False, None), "is_causal": (True, False)}
    odd = {"output_multiplier": (1.0, None), "final_logit_softcapping": (None,), "projector_type": (None,), "attention_sink_bias": (False, None),
           "attention_value_scale": (None,), "conv_kernel_size": (TAPS,)}
    for where, want in ((cfg, plain), (d, odd)):
        for k, v in want.items():
            if where.get(k) not in v:
                raise S.ConvertError(f"config.json: {k} is {where.get(k)!r}, which this converter does not write")
    if cfg.get("architectures") != ["DFlash2DraftModel"] or rope.get("rope_type", "default") != "default" or \
            rope.get("partial_rotary_factor", 1.0) != 1.0 or d.get("causal", cfg["is_causal"]) != cfg["is_causal"]:
        raise S.ConvertError("config.json: not a DFlash2DraftModel, a scaled rotation, or two answers about its causality")
    kinds, targets = cfg["layer_types"], d["target_layer_ids"]
    if len(kinds) != cfg["num_hidden_layers"] or set(kinds) - {"sliding_attention", "full_attention"} or targets != sorted(set(targets)):
        raise S.ConvertError(f"config.json: layer types {kinds}, target layers {targets}")
    return {
        "layers": len(kinds), "n_embd": cfg["hidden_size"], "n_ff": cfg["intermediate_size"], "n_head": cfg["num_attention_heads"],
        "n_kv": cfg["num_key_value_heads"], "head_dim": cfg["head_dim"], "n_vocab": cfg["vocab_size"], "eps": cfg["rms_norm_eps"],
        "rope_theta": rope.get("rope_theta", cfg.get("rope_theta")), "block": d["block_size"], "mask_id": d["mask_token_id"],
        "causal": int(cfg["is_causal"]), "conv_group": d["conv_group_size"], "rank": d["selector_rank"], "top_k": d["selector_top_k"],
        # the residual after each of these blocks of the model
        "targets": targets, "windows": [cfg["sliding_window"] if k == "sliding_attention" else FULL_WINDOW for k in kinds],
    }


def plan(g: dict, ck: Checkpoint) -> dict:
    """name -> (type, shape in GGUF order, what makes its bytes)."""
    E, F, R, V, H, D = (g[k] for k in ("n_embd", "n_ff", "rank", "n_vocab", "n_head", "head_dim"))
    if g["n_kv"] != CARDS or H % CARDS or F % (CARDS * 32) or D % 32 or E % 32:
        raise S.ConvertError("config.json: widths that do not split over two cards in whole units")
    out: dict = {}

    def floats(to, *parts):
        x = np.stack([S._bf16_to_f32(np.asarray(p)).reshape(p.shape) for p in parts]) if len(parts) > 1 else S._bf16_to_f32(np.asarray(parts[0])).reshape(parts[0].shape)
        if not np.all(np.isfinite(x)):
            raise S.ConvertError(f"{to}: a value that is not finite")
        out[to] = F32, x.shape[::-1], lambda: x

    def plain(to, x):
        out[to] = BF16, x.shape[::-1], lambda: x

    def bf16(to, x):
        out[to] = UNITS + BF16, x.shape[::-1], lambda: U.pack_bf16(np.asarray(x))

    def q8(to, *parts):
        """Rows one after another."""
        rows, cols = sum(len(p) for p in parts), parts[0].shape[1]

        def make():
            f = S._bf16_to_f32(np.concatenate([np.asarray(p) for p in parts]))
            f[np.abs(f) < 1e-30] = 0
            return U.pack(U.Q8_0, np.frombuffer(S.q8_0(f), np.uint8).reshape(rows, cols // 32, U.BLOCK[U.Q8_0]))
        out[to] = UNITS + U.Q8_0, (cols, rows), make

    n = len(g["targets"])
    q8("fc", ck.get("fc.weight", E, n * E))
    floats("hidden_norm", ck.get("hidden_norm.weight", E))
    floats("norm", ck.get("norm.weight", E))
    bf16("selector", ck.get("candidate_selector.hidden_projection.weight", R, E))
    plain("selector_pred", ck.get("candidate_selector.predecessor_codebook", V, R))
    plain("selector_succ", ck.get("candidate_selector.successor_codebook", V, R))
    layers = range(g["layers"])
    p = [f"layers.{l}." for l in layers]
    floats("k_norm", *[ck.get(p[l] + "self_attn.k_norm.weight", D) for l in layers])
    kv = [[ck.get(f"{p[l]}self_attn.{w}_proj.weight", CARDS * D, E) for w in "kv"] for l in layers]
    for c in range(CARDS):
        q8(f"context.{c}", *[x[c * D:(c + 1) * D] for l in layers for x in kv[l]])
    for l in layers:
        b, C = f"blk.{l}.", SIDES * TAPS * (E // g["conv_group"])
        q, o = ck.get(p[l] + "self_attn.q_proj.weight", H * D, E), ck.get(p[l] + "self_attn.o_proj.weight", E, H * D)
        gate, up = (ck.get(f"{p[l]}mlp.{w}_proj.weight", F, E) for w in ("gate", "up"))
        down = ck.get(p[l] + "mlp.down_proj.weight", E, F)
        floats(b + "q_norm", ck.get(p[l] + "self_attn.q_norm.weight", D))
        for half, name, norm in (("attention_conv", "attn", "input_layernorm"), ("mlp_conv", "ffn", "post_attention_layernorm")):
            floats(b + name + "_norm", ck.get(f"{p[l]}{norm}.weight", E))
            floats(b + name + "_base", ck.get(f"{p[l]}{half}.base_kernel", SIDES, TAPS, E))
            bf16(b + name + "_conv", ck.get(f"{p[l]}{half}.kernel_projection.weight", C, E))
        for c in range(CARDS):
            heads, hidden = (slice(c * n // CARDS, (c + 1) * n // CARDS) for n in (H * D, F))
            q8(b + f"attn_in.{c}", q[heads], *[x[c * D:(c + 1) * D] for x in kv[l]])
            q8(b + f"attn_out.{c}", o[:, heads])
            q8(b + f"ffn_in.{c}", gate[hidden], up[hidden])
            q8(b + f"ffn_out.{c}", down[:, hidden])
    if ck.rest():
        raise S.ConvertError(f"{ck.path}: tensors this drafter does not have: {', '.join(ck.rest()[:4])}")
    return out


def size_of(type_id: int, shape) -> int:
    n = int(np.prod(shape))
    return n // 32 * U.BLOCK[U.Q8_0] if type_id == UNITS + U.Q8_0 else n * (4 if type_id == F32 else 2)


def convert(src, out) -> int:
    src, out = Path(src), Path(out)
    if out.exists():
        raise FileExistsError(out)
    raw = (src / "config.json").read_bytes()
    g, weights = geometry(json.loads(raw)), src / "model.safetensors"

    def bytes_of(name, size, make):
        data = np.ascontiguousarray(make()).tobytes()
        if len(data) != size:
            raise S.ConvertError(f"{name}: {len(data)} bytes, expected {size}")
        yield data

    tensors, parts = {}, []
    for name, (ty, shape, make) in plan(g, Checkpoint(weights)).items():
        size = size_of(ty, shape)
        tensors[name] = {"type": TYPE_NAME[ty], "type_id": ty, "shape": [int(d) for d in shape], "bytes": size}
        parts.append(Stream(size, bytes_of(name, size, make)))
    meta = {"format": "granite", "version": 2, "arch": ARCH, "dflash2": g, "tensors": tensors,
            "checkpoint": {"model_safetensors_sha256": file_sha256(weights), "config_sha256": hashlib.sha256(raw).hexdigest(),
                           "projections": "BF16 rounded once to Q8_0"}}
    tmp = Path(str(out) + ".partial")
    w = ModelWriter(str(tmp))
    try:
        for t, at in zip(tensors.values(), w.add_parts("dflash2", parts), strict=True):
            t["offset"] = at
        w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
        w.close()
        check = ModelFile(str(tmp))
        if not all(check.verify(key) for key in check.names()):
            raise S.ConvertError("a section that does not match its hash after writing")
        tmp.rename(out)
    except BaseException:
        w.f.close()
        tmp.unlink(missing_ok=True)
        raise
    return len(tensors)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    try:
        print(f"{convert(args.src, args.out)} tensors")
    except (S.ConvertError, OSError, KeyError) as e:
        sys.exit(f"{type(e).__name__}: {e}")
