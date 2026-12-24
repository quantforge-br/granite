"""Inkling 2's DFlash 2 drafter (a DFlash2DraftModel checkpoint: config.json and model.safetensors, BF16) as the drafter
file the Inkling 2 engine takes with --drafter.

    python3 tools/convert/inkling2_dflash2.py CHECKPOINT_DIR OUT.granite

The matrices and the selector's codebooks stay the checkpoint's BF16 (the engine rounds the matrices as it loads them, and
leaves out the codebooks' rows past the tokenizer's); norms and the convolutions' base kernels are widened to F32. The
drafter reads the model's own token embedding, embedding norm and head, so the file holds none of them."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile, ModelWriter, Stream  # noqa: E402
from model_sections import read_safetensors_header  # noqa: E402

ARCH = "inkling2.dflash2"
SECTION = "dflash2"
TYPE_IDS = {"F32": 0, "BF16": 30}
CHUNK = 16 << 20


def widen(bf16):
    return (np.asarray(bf16).astype(np.uint32) << 16).view(np.float32)


def chunks(flat):
    for i in range(0, flat.size, CHUNK):
        yield flat[i:i + CHUNK].tobytes()


class Checkpoint:
    """The safetensors file's BF16 tensors, mapped; `left` holds the names not asked for yet."""

    def __init__(self, path):
        self.path = path
        self.head, self.base = read_safetensors_header(str(path))
        self.left = {k for k in self.head if k != "__metadata__"}

    def get(self, name, shape):
        t = self.head.get(name)
        if t is None or t["dtype"] != "BF16" or tuple(t["shape"]) != tuple(shape):
            raise ValueError(f"{name}: {'missing' if t is None else t['dtype'] + ' ' + str(t['shape'])}, expected BF16 {list(shape)}")
        at, end = t["data_offsets"]
        if end - at != 2 * int(np.prod(shape)):
            raise ValueError(f"{name}: {end - at} bytes for BF16 {list(shape)}")
        self.left.discard(name)
        return np.memmap(self.path, np.uint16, "r", self.base + at, tuple(shape))


def geometry(cfg):
    """The engine's settings from config.json; a ValueError for a drafter it would run differently."""
    d = cfg.get("dflash_config", {})
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        raise ValueError("not a DFlash2DraftModel checkpoint")
    if cfg.get("hidden_act") != "silu" or cfg.get("is_causal") is not False or cfg.get("attention_bias"):
        raise ValueError("a drafter this converter does not write (it takes SiLU, a block that is not causal and no biases)")
    if d.get("selector_softcap_mode") != "after_correction" or not d.get("final_logit_softcapping"):
        raise ValueError("a selector this converter does not write (it takes the softcap after the correction)")
    kinds = cfg["layer_types"]
    if len(kinds) != cfg["num_hidden_layers"] or set(kinds) != {"sliding_attention"}:
        raise ValueError(f"layer types {kinds}, expected sliding_attention for every layer")
    rope = cfg.get("rope_parameters") or {"rope_type": "default", "rope_theta": cfg.get("rope_theta")}
    if rope.get("rope_type") != "default" or not rope.get("rope_theta"):
        raise ValueError(f"rotary positions {rope}")
    return {
        "layers": len(kinds), "n_embd": cfg["hidden_size"], "n_ff": cfg["intermediate_size"],
        "n_head": cfg["num_attention_heads"], "n_kv": cfg["num_key_value_heads"], "head_dim": cfg["head_dim"],
        "n_vocab": cfg["vocab_size"], "eps": cfg["rms_norm_eps"], "rope_theta": rope["rope_theta"], "window": cfg["sliding_window"],
        "block": d["block_size"], "mask_id": d["mask_token_id"], "conv_taps": d["conv_kernel_size"],
        "conv_group": d["conv_group_size"], "rank": d["selector_rank"], "top_k": d["selector_top_k"],
        "softcap": d["final_logit_softcapping"], "targets": d["target_layer_ids"], "target_layers": cfg["num_target_layers"],
    }


def plan(g, ck):
    """(name, type, the checkpoint's tensor) for every tensor of the file."""
    E, F, R, V, T, H = g["n_embd"], g["n_ff"], g["rank"], g["n_vocab"], g["conv_taps"], g["head_dim"]
    Q, KV, C = g["n_head"] * H, g["n_kv"] * H, 2 * T * (E // g["conv_group"])
    sel = "candidate_selector."
    out = [("fc.weight", "BF16", ck.get("fc.weight", (E, len(g["targets"]) * E))),
           ("hidden_norm.weight", "F32", ck.get("hidden_norm.weight", (E,))),
           ("norm.weight", "F32", ck.get("norm.weight", (E,))),
           ("selector.weight", "BF16", ck.get(sel + "hidden_projection.weight", (R, E))),
           ("selector_pred.weight", "BF16", ck.get(sel + "predecessor_codebook", (V, R))),
           ("selector_succ.weight", "BF16", ck.get(sel + "successor_codebook", (V, R)))]
    for l in range(g["layers"]):
        p, b = f"layers.{l}.", f"blk.{l}."
        a, m = p + "self_attn.", p + "mlp."
        out += [
            (b + "attn_norm.weight", "F32", ck.get(p + "input_layernorm.weight", (E,))),
            (b + "ffn_norm.weight", "F32", ck.get(p + "post_attention_layernorm.weight", (E,))),
            (b + "attn_q_norm.weight", "F32", ck.get(a + "q_norm.weight", (H,))),
            (b + "attn_k_norm.weight", "F32", ck.get(a + "k_norm.weight", (H,))),
            (b + "attn_q.weight", "BF16", ck.get(a + "q_proj.weight", (Q, E))),
            (b + "attn_k.weight", "BF16", ck.get(a + "k_proj.weight", (KV, E))),
            (b + "attn_v.weight", "BF16", ck.get(a + "v_proj.weight", (KV, E))),
            (b + "attn_output.weight", "BF16", ck.get(a + "o_proj.weight", (E, Q))),
            (b + "ffn_gate.weight", "BF16", ck.get(m + "gate_proj.weight", (F, E))),
            (b + "ffn_up.weight", "BF16", ck.get(m + "up_proj.weight", (F, E))),
            (b + "ffn_down.weight", "BF16", ck.get(m + "down_proj.weight", (E, F))),
        ]
        for half, name in (("attention_conv.", "attn"), ("mlp_conv.", "ffn")):
            out += [(b + name + "_conv.weight", "BF16", ck.get(p + half + "kernel_projection.weight", (C, E))),
                    (b + name + "_conv.base", "F32", ck.get(p + half + "base_kernel", (2, T, E)))]
    if ck.left:
        raise ValueError(f"tensors this converter does not know: {', '.join(sorted(ck.left)[:4])}")
    return out


def convert(src, out):
    src, out = Path(src), Path(out)
    if out.exists():
        raise FileExistsError(out)
    cfg_raw = (src / "config.json").read_bytes()
    g = geometry(json.loads(cfg_raw))
    weights = src / "model.safetensors"
    parts, tensors = [], {}
    for name, kind, values in plan(g, Checkpoint(weights)):
        if kind == "F32":
            parts.append(widen(values).tobytes())
            size = 2 * values.nbytes
        else:
            size = values.nbytes
            parts.append(Stream(size, chunks(values.reshape(-1))))
        # shapes in GGUF order, innermost first
        tensors[f"{SECTION}.{name}"] = {"type": kind, "type_id": TYPE_IDS[kind], "shape": list(values.shape)[::-1], "bytes": size,
                                        "section": SECTION}
    sha = hashlib.sha256()
    with weights.open("rb") as f:
        while chunk := f.read(4 * CHUNK):
            sha.update(chunk)
    tmp = out.with_suffix(".partial")
    w = ModelWriter(str(tmp))
    try:
        for t, off in zip(tensors.values(), w.add_parts(SECTION, parts)):
            t["offset"] = off
        meta = {"format": "granite", "version": 2, "arch": ARCH, "dflash2": g, "tensors": tensors,
                "checkpoint": {"model_safetensors_sha256": sha.hexdigest(), "config_sha256": hashlib.sha256(cfg_raw).hexdigest()}}
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
        check = ModelFile(str(tmp))
        if not all(check.verify(key) for key in check.names()):
            raise ValueError("bad hash after writing")
        tmp.rename(out)
    except BaseException:                       # no partial file is left behind
        w.f.close()
        tmp.unlink(missing_ok=True)
        raise
    return len(tensors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(f"{convert(args.src, args.out)} tensors")
