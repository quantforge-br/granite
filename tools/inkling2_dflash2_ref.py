#!/usr/bin/env python3
"""Inkling 2's DFlash 2 drafter in plain numpy, against what the engine's drafter did.

    granite ... --drafter DRAFTER --diag-dump DIR
    python3 tools/inkling2_dflash2_ref.py CHECKPOINT_DIR PACK.granite DIR/dflash2.bin

The dump holds the target's features of every row run and, for the first blocks, the drafter's outputs
(src/models/inkling2/dflash2.cpp). This runs the same blocks from the checkpoint's BF16 weights in fp32 (the norms, the
rotary angles and the attention's softmax in fp64), with the pack's embedding, embedding norm and head, and compares:

  hidden      the draft rows' final normed states: relative RMS error and the lowest cosine of a row
  drafts      the engine's path against the reference's, by row; a row after a difference has another token before it
  screen      the engine's candidates against the 16 likeliest of the head's exact logits of its own states
  walk        the engine's path against the reference selector's over the engine's own candidates and states

With --as-engine the weights take the engine's roundings first (Q8_0, then NVFP4 for the block's products and the
selector's projection): what is left is the products' own rounding of their inputs, so a wrong graph shows here."""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "convert"))
from inkling2_dflash2 import Checkpoint, geometry, plan, widen  # noqa: E402
from model_file import ModelFile  # noqa: E402

TARGETS = 4


def rms(x, w, eps):
    x64 = x.astype(np.float64)
    return (x64 / np.sqrt((x64 ** 2).mean(-1, keepdims=True) + eps) * w).astype(np.float32)


def q8_0(w):
    """ggml's reference Q8_0, back in fp32."""
    b = w.reshape(-1, 32)
    peak = np.take_along_axis(b, np.abs(b).argmax(1)[:, None], 1)
    scale = np.abs(peak) / 127
    inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale > 0)
    x = b * inv
    return (np.trunc(x + np.copysign(0.5, x)) * scale.astype(np.float16)).reshape(w.shape).astype(np.float32)


def nvfp4(w):
    """granite::kernels::nvfp4p::from_q8, back in fp32."""
    values, edges = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6]), np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
    b = w.reshape(-1, 16).astype(np.float64)
    gs = np.abs(b).max() / (6 * 448) or 1.0
    want = np.abs(b).max(1, keepdims=True) / (6 * gs)
    exp = np.clip(np.floor(np.log2(np.maximum(want, 1e-30))), -6, 8)
    scale = np.minimum(np.rint(want / 2 ** (exp - 3)) * 2 ** (exp - 3), 448) * gs   # E4M3
    x = np.divide(b, scale, out=np.zeros_like(b), where=scale > 0)
    a = np.abs(x)
    code = np.searchsorted(edges, a, "right")
    code -= (code > 0) & (a == edges[code - 1]) & (code % 2 == 1)   # a tie takes the even code
    return (np.copysign(values[code], x) * scale).reshape(w.shape).astype(np.float32)


class Target:
    """The pack's rows the drafter reads."""

    def __init__(self, path):
        f = ModelFile(path)
        self.path, self.tensors = path, json.loads(f.read("meta"))["tensors"]
        self.base = {s: f.section(s)[0] for s in f.names()}

    def rows(self, name, rows=None):
        t = self.tensors[name]
        n = t["shape"][0]
        total = t["shape"][1] if len(t["shape"]) > 1 else 1
        raw = np.memmap(self.path, np.uint8, "r", self.base[t.get("section", "gguf")] + t["offset"], (total, t["bytes"] // total))
        raw = raw if rows is None else raw[rows]
        if t["type_id"] == 0:
            return np.ascontiguousarray(raw).view(np.float32).reshape(-1, n)
        if t["type_id"] == 30:
            return widen(np.ascontiguousarray(raw).view(np.uint16)).reshape(-1, n)
        if t["type_id"] != 8:
            raise ValueError(f"{name}: type {t['type_id']}")
        out = np.empty((len(raw), n), np.float32)
        for i in range(0, len(raw), 8192):
            b = np.ascontiguousarray(raw[i:i + 8192]).reshape(-1, n // 32, 34)
            scale = b[:, :, :2].copy().view(np.float16).astype(np.float32)
            out[i:i + 8192] = (b[:, :, 2:].view(np.int8) * scale).reshape(-1, n)
        return out


class Drafter:
    def __init__(self, folder, target, as_engine=False):
        self.g = g = geometry(json.loads((Path(folder) / "config.json").read_text()))
        books = ("selector_pred.weight", "selector_succ.weight")   # gathered by row, kept as stored
        self.w = {n: v if n in books else widen(v) for n, _, v in plan(g, Checkpoint(Path(folder) / "model.safetensors"))}
        self.ctx = {n: self.w[n] for n in self.w if n.endswith(("attn_k.weight", "attn_v.weight"))}   # the context's products
        if as_engine:
            self.ctx = {n: q8_0(v) for n, v in self.ctx.items()}
            self.w["fc.weight"] = q8_0(self.w["fc.weight"])
            for n, v in self.w.items():
                if n == "selector.weight" or n.startswith("blk.") and v.ndim == 2 and n.endswith(".weight"):
                    self.w[n] = nvfp4(q8_0(v))
        self.target, self.head = target, target.rows("output.weight")
        self.embed_norm = target.rows("token_embd_norm.weight")[0]
        hd = g["head_dim"]
        self.freq = g["rope_theta"] ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
        self.keys = [{} for _ in range(g["layers"])]     # by position: each layer's context keys and values

    def rotate(self, x, pos):
        a = np.asarray(pos, np.float64)[:, None, None] * self.freq
        lo, hi = np.split(x.astype(np.float64), 2, axis=-1)
        return np.concatenate([lo * np.cos(a) - hi * np.sin(a), hi * np.cos(a) + lo * np.sin(a)], -1).astype(np.float32)

    def key_values(self, l, x, pos, w):
        g, b = self.g, f"blk.{l}."
        k = (x @ w[b + "attn_k.weight"].T).reshape(len(x), g["n_kv"], g["head_dim"])
        v = (x @ w[b + "attn_v.weight"].T).reshape(len(x), g["n_kv"], g["head_dim"])
        return self.rotate(rms(k, self.w[b + "attn_k_norm.weight"], g["eps"]), pos), v

    def context(self, pos0, feats):
        """feats [rows][targets * width]"""
        c = rms(feats @ self.w["fc.weight"].T, self.w["hidden_norm.weight"], self.g["eps"])
        for l, cache in enumerate(self.keys):
            k, v = self.key_values(l, c, np.arange(pos0, pos0 + len(c)), self.ctx)
            for i in range(len(c)):
                cache[pos0 + i] = (k[i], v[i])

    def conv(self, x, dyn, base):
        """out[t] = sum over taps o of (base[o] + dyn[t][o] by group) * x[t - o]"""
        out = np.zeros_like(x)
        for o in range(self.g["conv_taps"]):
            out[o:] += (base[o] + np.repeat(dyn[o:, o], self.g["conv_group"], axis=-1)) * x[:len(x) - o]
        return out

    def half(self, x, norm, conv, inner):
        """x + conv_out(inner(conv_in(rms(x) * norm)))"""
        y = rms(x, self.w[norm], self.g["eps"])
        dyn = (y @ self.w[conv + ".weight"].T).reshape(len(x), 2, self.g["conv_taps"], -1)
        base = self.w[conv + ".base"]
        return x + self.conv(inner(self.conv(y, dyn[:, 0], base[0])), dyn[:, 1], base[1])

    def attention(self, l, u, pos):
        g, b = self.g, f"blk.{l}."
        q = (u @ self.w[b + "attn_q.weight"].T).reshape(len(u), g["n_head"], g["head_dim"])
        q = self.rotate(rms(q, self.w[b + "attn_q_norm.weight"], g["eps"]), pos)
        ctx = [p for p in range(max(0, pos[0] - g["window"] + 1), pos[0]) if p in self.keys[l]]
        k, v = self.key_values(l, u, pos, self.w)
        k = np.concatenate([*(self.keys[l][p][0][None] for p in ctx), k])
        v = np.concatenate([*(self.keys[l][p][1][None] for p in ctx), v])
        seen = np.abs(pos[:, None] - np.concatenate([ctx, pos])[None]) < g["window"]
        rep = g["n_head"] // g["n_kv"]
        score = np.einsum("thd,khd->htk", q.astype(np.float64), np.repeat(k, rep, axis=1)) / np.sqrt(g["head_dim"])
        score = np.where(seen[None], score, -np.inf)
        p = np.exp(score - score.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        return np.einsum("htk,khd->thd", p, np.repeat(v, rep, axis=1)).reshape(len(u), -1).astype(np.float32) @ self.w[b + "attn_output.weight"].T

    def mlp(self, l, u):
        b = f"blk.{l}."
        gate = (u @ self.w[b + "ffn_gate.weight"].T).astype(np.float64)
        return (gate / (1 + np.exp(-gate)) * (u @ self.w[b + "ffn_up.weight"].T)).astype(np.float32) @ self.w[b + "ffn_down.weight"].T

    def block(self, anchor, pos0):
        """The final normed states of rows 1 .. block - 1."""
        g = self.g
        x = rms(self.target.rows("token_embd.weight", [anchor] + [g["mask_id"]] * (g["block"] - 1)), self.embed_norm, g["eps"])
        pos = np.arange(pos0, pos0 + g["block"])
        for l in range(g["layers"]):
            b = f"blk.{l}."
            x = self.half(x, b + "attn_norm.weight", b + "attn_conv", lambda u: self.attention(l, u, pos))
            x = self.half(x, b + "ffn_norm.weight", b + "ffn_conv", lambda u: self.mlp(l, u))
        return rms(x[1:], self.w["norm.weight"], g["eps"])

    def candidates(self, h):
        logits = h @ self.head.T
        ids = np.argsort(-logits, axis=-1, kind="stable")[:, :self.g["top_k"]]
        return ids, np.take_along_axis(logits, ids, -1)

    def walk(self, h, ids, raw, anchor):
        s = h @ self.w["selector.weight"].T
        pred, succ, cap = self.w["selector_pred.weight"], self.w["selector_succ.weight"], self.g["softcap"]
        prev, path, chance = anchor, [], []
        for r in range(len(h)):
            score = raw[r] + widen(succ[ids[r]]).astype(np.float64) @ (widen(pred[prev]).astype(np.float64) * s[r])
            best = int(score.argmax())
            soft = cap * np.tanh(score / cap)
            chance.append(1 / np.exp(soft - soft[best]).sum())
            prev = int(ids[r][best])
            path.append(prev)
        return np.array(path), np.array(chance)


def records(path, width, top, rank, vocab):
    with open(path, "rb") as f:
        take = lambda t, *shape: np.frombuffer(f.read(int(np.prod(shape)) * 4), t).reshape(shape)
        while kind := f.read(1):
            pos, = struct.unpack("<q", f.read(8))
            if kind == b"C":
                n, = struct.unpack("<i", f.read(4))
                yield "C", pos, take(np.float32, TARGETS, n, width).transpose(1, 0, 2).reshape(n, -1)
            else:
                anchor, n = struct.unpack("<2i", f.read(8))
                yield "B", pos, dict(anchor=anchor, h=take(np.float32, n, width), ids=take(np.int32, n, top), raw=take(np.float32, n, top),
                                     s=take(np.float32, n, rank), path=take(np.int32, n), conf=take(np.float32, n), logits=take(np.float32, n, vocab))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("pack")
    p.add_argument("dump")
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--as-engine", action="store_true")
    args = p.parse_args()
    d = Drafter(args.checkpoint, Target(args.pack), args.as_engine)
    g = d.g
    blocks = rows = same = lead = screened = walked = 0
    errors, cosines, chances, first = [], [], [], 0
    for kind, pos, r in records(args.dump, g["n_embd"], g["top_k"], g["rank"], len(d.head)):
        if kind == "C":
            d.context(pos, r)
            continue
        n = len(r["h"])
        h = d.block(r["anchor"], pos)[:n]
        path, chance = d.walk(h, *d.candidates(h), r["anchor"])
        err = np.linalg.norm(h - r["h"]) / np.linalg.norm(h)
        cos = ((h * r["h"]).sum(-1) / np.linalg.norm(h, axis=-1) / np.linalg.norm(r["h"], axis=-1)).min()
        order = np.argsort(-r["logits"], axis=-1, kind="stable")[:, :g["top_k"]]
        kept = sum(len(set(a) & set(b)) for a, b in zip(order.tolist(), r["ids"].tolist()))
        again, c2 = d.walk(r["h"], r["ids"], r["raw"], r["anchor"])
        agree = path == r["path"]
        run = n if agree.all() else int(agree.argmin())
        print(f"block at {pos:6d}: hidden error {err:.4f}, lowest cosine {cos:.5f}; drafts {int(agree.sum())}/{n} the same, the first "
              f"{run}; screen {kept}/{order.size}; walk {int((again == r['path']).sum())}/{n}; chance off by {np.abs(c2 - r['conf']).max():.1e}")
        blocks, rows, same, lead = blocks + 1, rows + n, same + int(agree.sum()), lead + run
        first += int((order[:, 0] == r["ids"][:, 0]).sum())
        screened, walked = screened + kept, walked + int((again == r["path"]).sum())
        errors.append(err), cosines.append(cos), chances.append(np.abs(c2 - r["conf"]).max())
        if blocks == args.blocks:
            break
    if not blocks:
        sys.exit("no blocks in the dump")
    print(f"{blocks} blocks, {rows} drafts: hidden error mean {np.mean(errors):.4f} max {np.max(errors):.4f}, lowest cosine {min(cosines):.5f}; "
          f"drafts the reference's {same}/{rows} ({lead} before a block's first difference); screen {screened}/{rows * g['top_k']}, its first "
          f"{first}/{rows}; walk {walked}/{rows}, chance off by at most {max(chances):.1e}")


if __name__ == "__main__":
    main()
