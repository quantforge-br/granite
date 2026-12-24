"""NemoChonk Nano's DFlash 2 drafter (a DFlash2DraftModel checkpoint: config.json and model.safetensors, BF16) as the
drafter file the Mistral 5 engine takes with --drafter.

    python3 tools/convert/mistral5_dflash2.py CHECKPOINT_DIR OUT.granite

The projections (fc, each layer's q, k, v and o, its MLP) are rounded once from BF16 to MXFP6: E2M3 codes under a
power-of-two scale per 32 values, of two scales the one of the lower squared error (--codes e4m3: MXFP8, E4M3 codes
under the smallest such scale). A layer's q, k and v are one matrix, its gate and up another. The convolutions' kernel
projections, the selector's projection and its two codebooks stay BF16; norms and base kernels are F32. The drafter
reads the model's own token embedding and head, so the file holds neither."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "migrations"))
from mistral5_mxfp6 import E2M3, E4M3, pack_groups  # noqa: E402
from model_file import ModelFile, ModelWriter, Stream  # noqa: E402
from model_sections import read_safetensors_header  # noqa: E402

ARCH = "mistral5.dflash2"
TYPE_IDS = {"F32": 0, "BF16": 30, "MXFP8": 46, "MXFP6": 1002}
GLOBAL_WINDOW = 16384                          # what a full_attention layer reads back: the reference runtime's bound
ROWS = 2048                                    # rows of a matrix rounded in one pass
TABLES = {"e2m3": E2M3, "e4m3": E4M3[:127]}    # E4M3's last code is NaN


def round_groups(values, codes):
    """[n][32] fp32 values as blocks' bytes ([n / 4] blocks of 4 UE8M0 scales, then each group's codes), with the squared
    error and the squared values."""
    six = codes == "e2m3"
    table = TABLES[codes]
    edges, top = (table[1:] + table[:-1]) / 2, float(table[-1])
    mag = np.abs(values)
    amax = mag.max(axis=1)
    live = amax > 0
    first = np.ceil(np.log2(np.where(live, amax, 1) / top)).astype(np.int32)
    best = None
    for s in (first, first - 1) if six else (first,):
        a = np.ldexp(mag, -s[:, None])
        idx = np.searchsorted(edges, np.minimum(a, top))
        err = ((table[idx] - a) ** 2).sum(axis=1, dtype=np.float64) * np.ldexp(1.0, 2 * s)
        if best is None:
            best = [idx, s, err]
        else:
            take = err < best[2]
            best[0][take], best[1][take], best[2][take] = idx[take], s[take], err[take]
    idx, s, err = best
    scale = np.where(live, 127 + s, 127)
    if scale.min() < 10 or scale.max() > 240:
        raise ValueError("scale out of range")
    signed = (idx | np.where(np.signbit(values), 32 if six else 128, 0) * (idx != 0)).astype(np.uint8)
    out = np.empty((len(values) // 4, 100 if six else 132), np.uint8)
    out[:, :4] = scale.reshape(-1, 4)
    out[:, 4:] = (pack_groups(signed) if six else signed).reshape(len(out), -1)
    return out.tobytes(), float(err.sum()), float((mag.astype(np.float64) ** 2).sum())


def widen(bf16):
    return (bf16.astype(np.uint32) << 16).view(np.float32)


class Checkpoint:
    """The safetensors file's BF16 tensors, mapped."""

    def __init__(self, path):
        self.path = path
        self.head, self.base = read_safetensors_header(str(path))

    def get(self, name, shape):
        t = self.head.get(name)
        if t is None or t["dtype"] != "BF16" or tuple(t["shape"]) != tuple(shape):
            raise ValueError(f"{name}: {'missing' if t is None else t['dtype'] + ' ' + str(t['shape'])}, expected BF16 {list(shape)}")
        return np.memmap(self.path, np.uint16, "r", self.base + t["data_offsets"][0], tuple(shape))


SUBLAYERS = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"   # the Nano's: M and * mixers
TAPS = 4                                       # of the engine's convolutions; a shorter one's further taps are zero


def readouts(cfg):
    """The target's mixers whose readouts the drafter reads, and how many mixers the target has."""
    d = cfg.get("dflash_config", {})
    slots, count = d.get("target_layer_ids"), cfg.get("num_target_layers")
    if d.get("tap_mode") == "block_readout":
        if not isinstance(count, int) or not isinstance(slots, list) or not slots or not all(isinstance(s, int) and 0 <= s < count for s in slots):
            raise ValueError(f"slots {slots} do not name the target's {count} mixers")
        return slots, count
    # `readout` counts every sublayer: a slot is the input of the mixer it names, or of the head, so the readout after
    # the mixer before it
    if d.get("tap_mode") != "readout" or count != len(SUBLAYERS):
        raise ValueError("not a drafter that taps the Nano's readouts")
    if not slots or slots[-1] != count or not all(0 < s < count and SUBLAYERS[s] in "M*" for s in slots[:-1]):
        raise ValueError(f"slots {slots} do not name mixers and the head")
    mixers = [sum(c in "M*" for c in SUBLAYERS[:s]) for s in [*slots, count]]
    return [m - 1 for m in mixers[:-1]], mixers[-1]


def pad_taps(x, taps):
    """A convolution's [2 sides * taps * n][...] rows with zero taps up to TAPS."""
    x = np.asarray(x)
    v = x.reshape(2, taps, -1)
    return np.concatenate([v, np.zeros((2, TAPS - taps, v.shape[2]), x.dtype)], 1).reshape(x.shape[0] // taps * TAPS, *x.shape[1:])


def geometry(cfg):
    d = cfg.get("dflash_config", {})
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        raise ValueError("not a DFlash2DraftModel checkpoint")
    targets, target_layers = readouts(cfg)
    if cfg.get("hidden_act") != "silu" or cfg.get("attention_bias") or not 1 <= d["conv_kernel_size"] <= TAPS:
        raise ValueError("a drafter this converter does not write")
    kinds = cfg["layer_types"]
    if len(kinds) != cfg["num_hidden_layers"] or set(kinds) - {"sliding_attention", "full_attention"}:
        raise ValueError(f"layer types {kinds}")
    bare = set(cfg.get("no_rope_layers", []))
    return {
        "layers": len(kinds), "n_embd": cfg["hidden_size"], "n_ff": cfg["intermediate_size"],
        "n_head": cfg["num_attention_heads"], "n_kv": cfg["num_key_value_heads"], "head_dim": cfg["head_dim"],
        "n_vocab": cfg["vocab_size"], "eps": cfg["rms_norm_eps"], "rope_theta": cfg["rope_theta"],
        "windows": [cfg["sliding_window"] if k == "sliding_attention" else GLOBAL_WINDOW for k in kinds],
        "rope": [0 if l in bare else 1 for l in range(len(kinds))],
        "block": d["block_size"], "mask_id": d["mask_token_id"], "conv_taps": TAPS, "causal": int(bool(cfg.get("is_causal"))),
        "conv_group": d["conv_group_size"], "rank": d["selector_rank"], "top_k": d["selector_top_k"],
        "targets": targets, "target_layers": target_layers,
    }


def plan(g, taps, ck):
    """(name, type, shape in GGUF order, the checkpoint's tensors stacked by rows) for every tensor of the file."""
    E, F, R, V = g["n_embd"], g["n_ff"], g["rank"], g["n_vocab"]
    Q, KV = g["n_head"] * g["head_dim"], g["n_kv"] * g["head_dim"]
    C = 2 * taps * (E // g["conv_group"])
    out = [("fc", "MX", [len(g["targets"]) * E, E], [ck.get("fc.weight", (E, len(g["targets"]) * E))]),
           ("hidden_norm", "F32", [E], [ck.get("hidden_norm.weight", (E,))]),
           ("norm", "F32", [E], [ck.get("norm.weight", (E,))]),
           ("selector", "BF16", [E, R], [ck.get("candidate_selector.hidden_projection.weight", (R, E))]),
           ("selector_pred", "BF16", [R, V], [ck.get("candidate_selector.predecessor_codebook", (V, R))]),
           ("selector_succ", "BF16", [R, V], [ck.get("candidate_selector.successor_codebook", (V, R))])]
    for l in range(g["layers"]):
        p, b = f"layers.{l}.", f"blk.{l}."
        a, m = p + "self_attn.", p + "mlp."
        out += [
            (b + "attn_norm", "F32", [E], [ck.get(p + "input_layernorm.weight", (E,))]),
            (b + "ffn_norm", "F32", [E], [ck.get(p + "post_attention_layernorm.weight", (E,))]),
            (b + "q_norm", "F32", [g["head_dim"]], [ck.get(a + "q_norm.weight", (g["head_dim"],))]),
            (b + "k_norm", "F32", [g["head_dim"]], [ck.get(a + "k_norm.weight", (g["head_dim"],))]),
            (b + "attn_qkv", "MX", [E, Q + 2 * KV], [ck.get(a + "q_proj.weight", (Q, E)), ck.get(a + "k_proj.weight", (KV, E)),
                                                    ck.get(a + "v_proj.weight", (KV, E))]),
            (b + "attn_out", "MX", [Q, E], [ck.get(a + "o_proj.weight", (E, Q))]),
            (b + "ffn_gate_up", "MX", [E, 2 * F], [ck.get(m + "gate_proj.weight", (F, E)), ck.get(m + "up_proj.weight", (F, E))]),
            (b + "ffn_down", "MX", [F, E], [ck.get(m + "down_proj.weight", (E, F))]),
        ]
        for half, name in (("attention_conv.", "attn"), ("mlp_conv.", "ffn")):
            conv, base = ck.get(p + half + "kernel_projection.weight", (C, E)), ck.get(p + half + "base_kernel", (2, taps, E))
            out += [(b + name + "_conv", "BF16", [E, C // taps * TAPS], [pad_taps(conv, taps)]),
                    (b + name + "_base", "F32", [E, TAPS, 2], [pad_taps(np.asarray(base).reshape(2 * taps, E), taps)])]
    return out


def convert(src, out, codes="e2m3"):
    src, out = Path(src), Path(out)
    if out.exists():
        raise FileExistsError(out)
    cfg_raw = (src / "config.json").read_bytes()
    cfg = json.loads(cfg_raw)
    g, taps = geometry(cfg), cfg["dflash_config"]["conv_kernel_size"]
    weights = src / "model.safetensors"
    ck = Checkpoint(weights)
    mx = "MXFP6" if codes == "e2m3" else "MXFP8"
    block = 100 if codes == "e2m3" else 132
    total = [0.0, 0.0]

    def rounded(parts):
        for part in parts:
            for r in range(0, len(part), ROWS):
                raw, err, power = round_groups(widen(np.asarray(part[r:r + ROWS])).reshape(-1, 32), codes)
                total[0] += err
                total[1] += power
                yield raw

    parts, tensors = [], {}
    for name, kind, shape, srcs in plan(g, taps, ck):
        rows = sum(len(s) for s in srcs)
        if kind == "MX":
            K = shape[0]
            if K % 128 or rows % 16:
                raise ValueError(f"{name}: [{rows}][{K}] is not whole blocks")
            size, kind = rows * (K // 128) * block, mx
            parts.append(Stream(size, rounded(srcs)))
        elif kind == "F32":
            data = b"".join(widen(np.asarray(s)).tobytes() for s in srcs)
            size = len(data)
            parts.append(data)
        else:
            size = sum(s.nbytes for s in srcs)
            parts.append(Stream(size, (np.asarray(s[r:r + ROWS]).tobytes() for s in srcs for r in range(0, len(s), ROWS))))
        tensors[name] = {"type": kind, "type_id": TYPE_IDS[kind], "shape": shape, "bytes": size}
    sha = hashlib.sha256()
    with weights.open("rb") as f:
        while chunk := f.read(64 << 20):
            sha.update(chunk)
    tmp = out.with_suffix(".partial")
    w = ModelWriter(str(tmp))
    try:
        for t, off in zip(tensors.values(), w.add_parts("dflash2", parts)):
            t["offset"] = off
        meta = {"format": "granite", "version": 2, "arch": ARCH, "dflash2": g, "tensors": tensors,
                "checkpoint": {"model_safetensors_sha256": sha.hexdigest(), "config_sha256": hashlib.sha256(cfg_raw).hexdigest(),
                               "projections": f"BF16 rounded once to {mx}"}}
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
    return len(tensors), (total[0] / total[1]) ** 0.5 if total[1] else 0.0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--codes", choices=sorted(TABLES), default="e2m3")
    args = p.parse_args()
    count, error = convert(args.src, args.out, args.codes)
    print(f"{count} tensors, the projections' relative RMS error {100 * error:.2f}%")
