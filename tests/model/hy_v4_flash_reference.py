"""Hy4.1-flash in FP32 on the CPU, from a GGUF's own weights: what the engine's hy_v4_flash is compared with.

Every weight is dequantized and every product, norm and softmax is in FP32: no activation is rounded, no cache row is
stored in a narrower type and no order of summation follows the engine's. The graph is that of llama.cpp's
src/models/hy-v4-flash.cpp for a sequence of text; there is no cache, the whole sequence is one batch. A picture's rows have
the positions of the release's get_rope_index, and a sliding layer sees the last rows before a row, as in the release.

    python tests/model/hy_v4_flash_reference.py MODEL.gguf ENGRAM.gguf IDS OUT [--rows N] [--threads N] [--keep REGEX]
        [--picture ROWS AT COLUMNS]...

IDS is a file of int32 token ids. OUT.npz gets `ids`, `logits` (FP32, a row a token) and the states whose names match
--keep: `streams.L` [rows][4][width] after layer L, `attn.L` and `ffn.L` its two sublayers' outputs after their norm,
`picks.L` the pools a sparse layer's rows chose, `experts.L` and `weights.L` its routed experts, `hidden` the head's input.
--picture: a file of FP32 rows in place of the embeddings of the tokens from AT on, in lines of COLUMNS rows, the newline's
among them. Needs numpy, and memory for a layer's 512 experts at a time only as they are used.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tools import ggufq                                                        # noqa: E402
from tools.gguf_reader import BLOCK_GEOMETRY, GGUFFile                          # noqa: E402

F = np.float32
ENGRAM_EPS = F(1.1920929e-07)


def dequantize(raw: np.ndarray, kind: str) -> np.ndarray:
    """[...][bytes of a row] -> FP32 values"""
    if kind == "F32":
        return raw.view("<f4").astype(F)
    if kind == "BF16":
        return (raw.view("<u2").astype(np.uint32) << 16).view(F)
    if kind == "Q1_0":
        blocks = raw.reshape(raw.shape[:-1] + (-1, 18))
        d = np.ascontiguousarray(blocks[..., :2]).view("<f2").astype(F)
        bits = np.unpackbits(blocks[..., 2:], axis=-1, bitorder="little")
        return np.where(bits != 0, d, -d).reshape(raw.shape[:-1] + (-1,))
    return ggufq.dequantize(raw, ggufq.GGMLQuantizationType[kind])


class Weights:
    def __init__(self, path: pathlib.Path, dequantizer=dequantize):
        self.file = GGUFFile(path)
        self.map = np.memmap(path, np.uint8, "r")
        self.at = {t.name: t for t in self.file.tensors}
        self.dequantizer = dequantizer

    def rows(self, name: str, first: int = 0, count: int | None = None) -> np.ndarray:
        """rows first .. first + count of a tensor, its outer dimensions flattened"""
        t = self.at[name]
        block, size = BLOCK_GEOMETRY[t.type_name]
        width = t.shape[0] // block * size
        total = t.elements // t.shape[0]
        count = total - first if count is None else count
        start = self.file.data_start + t.offset + first * width
        return self.dequantizer(np.array(self.map[start:start + count * width]).reshape(count, width), t.type_name)

    def __call__(self, name: str) -> np.ndarray:
        """the tensor with GGUF's dimensions outermost first"""
        return self.rows(name).reshape(self.at[name].shape[::-1])


def rms_norm(x: np.ndarray, eps) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + F(eps))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return F(1) / (F(1) + np.exp(-x))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def rope(x: np.ndarray, pos: np.ndarray, base: float) -> np.ndarray:
    """x [rows][...][64], its pairs (2 i, 2 i + 1) turned by the row's position [rows][3]: of pairs 0 .. 29 by time, line and
    column in turn, of the others by time"""
    half = x.shape[-1] // 2
    pair = np.arange(half)
    angle = pos.astype(np.float64)[:, np.where(pair < 30, pair % 3, 0)] * base ** (-pair / half)
    shape = (len(pos),) + (1,) * (x.ndim - 2) + (half,)
    cos, sin = np.cos(angle).astype(F).reshape(shape), np.sin(angle).astype(F).reshape(shape)
    a, b = x[..., 0::2], x[..., 1::2]
    return np.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(x.shape)


def positions(n: int, pictures) -> np.ndarray:
    """[n][3] of a sequence with pictures (at, columns, rows): time, line and column"""
    pos, at, next_ = np.empty((n, 3), np.int64), 0, 0
    for first, columns, rows in sorted(pictures, key=lambda p: p[0]):
        pos[at:first] = (next_ + np.arange(first - at))[:, None]
        next_ += first - at
        j = np.arange(len(rows))
        pos[first:first + len(rows)] = next_ + np.stack([0 * j, j // columns, j % columns], 1)
        at, next_ = first + len(rows), next_ + max(len(rows) // columns, columns)
    pos[at:] = (next_ + np.arange(n - at))[:, None]
    return pos


class Reference:
    kPool = 4

    def __init__(self, model: pathlib.Path, engram: pathlib.Path, threads: int = 8, dequantizer=dequantize):
        self.w = Weights(model, dequantizer)
        self.table = Weights(engram, dequantizer)
        self.pool = concurrent.futures.ThreadPoolExecutor(threads)
        self.threads = threads
        self.meta = lambda key: self.w.file.metadata["hy_v4_flash." + key]
        m = self.meta
        self.layers, self.width = m("block_count"), m("embedding_length")
        self.heads, self.window = m("attention.head_count"), m("attention.sliding_window_pattern")
        self.eps, self.hc_eps = m("attention.layer_norm_rms_epsilon"), m("hyper_connection.epsilon")
        self.engram_layers = list(m("ple.layers"))

    # ---- products over the pool's threads --------------------------------------------------------------------------
    def split(self, n: int):
        step = max(1, -(-n // self.threads))
        return [slice(i, min(n, i + step)) for i in range(0, n, step)]

    def over(self, fn, n: int) -> np.ndarray:
        """fn(slice of rows) for parts of n rows, joined"""
        return np.concatenate(list(self.pool.map(fn, self.split(n))))

    def mul(self, name: str, x: np.ndarray) -> np.ndarray:
        """x [rows][in] by a tensor of GGUF's shape [in, out]"""
        w = self.w(name).T
        return self.over(lambda s: x[s] @ w, len(x))

    # ---- the parts -------------------------------------------------------------------------------------------------
    def hyper(self, name: str, streams: np.ndarray):
        """the mix of the four streams a sublayer reads, and what its output is added to each with"""
        flat = rms_norm(streams.reshape(len(streams), -1), self.eps)
        mixes = self.mul(name + "_fn.weight", flat)
        scale, base = self.w(name + "_scale.weight"), self.w(name + "_base.weight")
        pre = sigmoid(mixes[:, :4] * scale[0] + base[:4]) + F(self.hc_eps)
        cur = np.einsum("nsw,ns->nw", streams, pre)
        if len(base) == 4:
            return cur, None
        return cur, sigmoid(mixes[:, 4:] * scale[1] + base[4:]) * F(self.meta("hyper_connection.magnitude")) + F(self.hc_eps)

    def engram_rows(self, ids: np.ndarray, e: int) -> np.ndarray:
        """the table rows [rows][16] of Engram layer e's n-grams that end at each token"""
        m, order, heads = self.meta, self.meta("ple.ngram_size"), self.meta("ple.heads_per_ngram")
        remap, pad = np.array(m("engram.token_map"), np.int64), m("engram.pad_token_id")
        columns = (order - 1) * heads
        mult = [int(v) for v in m("ple.layer_multipliers")[e * order:(e + 1) * order]]
        sizes = [int(v) for v in m("ple.head_vocab_sizes")[e * columns:(e + 1) * columns]]
        offsets = [int(v) for v in m("ple.head_offsets")[e * columns:(e + 1) * columns]]
        out = np.empty((len(ids), columns), np.int64)
        for n in range(len(ids)):
            rolling = 0
            for o in range(order):
                token = int(remap[ids[n - o]]) if n - o >= 0 else -1
                rolling ^= (int(remap[pad]) if token < 0 else token) * mult[o] & (1 << 64) - 1
                for h in range(heads if o else 0):
                    c = (o - 1) * heads + h
                    out[n, c] = rolling % sizes[c] + offsets[c]
        return out

    def engram(self, il: int, ids: np.ndarray, streams: np.ndarray, pictures=()) -> np.ndarray:
        """the streams with the n-grams added: to every row but a picture's and the padding's"""
        p, n = f"blk.{il}.engram_", len(ids)
        at = self.engram_rows(ids, self.engram_layers.index(il))
        name = self.table.file.tensors[0].name
        rows = np.stack([self.table.rows(name, int(r), 1)[0] for r in at.ravel()]).reshape(at.shape + (-1,))
        rows = rms_norm(rows, ENGRAM_EPS) * self.w(p + "lookup_norm.weight")
        valid = (np.array(self.meta("engram.token_map"), np.int64)[ids] >= 0) & (ids != self.meta("engram.pad_token_id"))
        for first, _, seen in pictures:
            valid[first:first + len(seen)] = False
        rows *= valid[:, None, None]
        kv = self.mul(p + "kv.weight", rows.reshape(n, -1)).reshape(n, 5, self.width) + self.w(p + "kv_b.weight")
        dot = rms_norm(streams, ENGRAM_EPS) * rms_norm(kv[:, :4], ENGRAM_EPS) * self.w(p + "gate.weight")
        dot = dot.sum(-1) * F(1 / np.sqrt(self.width))
        gate = sigmoid(np.sqrt(np.maximum(np.abs(dot), F(1e-6))) * np.where(dot < 0, F(-1), F(1)))
        signal = rms_norm(kv[:, 4], ENGRAM_EPS) * self.w(p + "pre_gamma.weight")
        delta = signal[:, None] * (gate[..., None] + self.w(p + "hc_scale.weight"))
        return streams + delta * valid[:, None, None]

    def pools(self, il: int, x: np.ndarray, qr: np.ndarray, pos: np.ndarray, base: float) -> list[np.ndarray]:
        """the pools each row of a sparse layer reads besides its own"""
        p, n, k = f"blk.{il}.indexer", len(x), self.kPool
        q = self.mul(p + ".attn_q_b.weight", qr).reshape(n, 16, 128)
        q[..., 64:] = rope(q[..., 64:], pos, base)
        key = rms_norm(self.mul(p + ".attn_k.weight", x), self.eps) * self.w(p + ".k_norm.weight")
        full = n // k
        value = self.mul(p + "_compressor_value.weight", key)[:full * k].reshape(full, k, 128)
        gate = self.mul(p + "_compressor_gate.weight", key)[:full * k].reshape(full, k, 128) + self.w(p + "_compressor_ape.weight")
        gate = np.exp(gate - gate.max(1, keepdims=True))
        pooled = (value * (gate / gate.sum(1, keepdims=True))).sum(1)
        pooled = rms_norm(pooled, self.eps) * self.w(p + "_compressor_norm.weight")
        pooled[:, 64:] = rope(pooled[:, 64:], pos[:full * k:k], base)
        weight = self.mul(p + ".proj.weight", x) * F(1 / np.sqrt(128 * 16))
        most = self.meta("attention.indexer.top_k") // k - 1

        def pick(s: slice):
            score = np.einsum("nhp,nh->np", np.maximum(q[s] @ pooled.T, F(0)), weight[s])
            out = []
            for row, own in zip(score, range(s.start, s.stop)):
                seen = row[:own // k]
                out.append(np.sort(np.argpartition(-seen, most)[:most]) if len(seen) > most else np.arange(len(seen)))
            return out
        return [r for part in self.pool.map(pick, self.split(n)) for r in part]

    def attention(self, il: int, x: np.ndarray, pos: np.ndarray, keep) -> np.ndarray:
        p, n, heads = f"blk.{il}.attn_", len(x), self.heads[il]
        base = self.meta("rope.freq_base_swa" if self.window[il] else "rope.freq_base")
        qr = rms_norm(self.mul(p + "q_a.weight", x), self.eps) * self.w(p + "q_a_norm.weight")
        q = self.mul(p + "q_b.weight", qr).reshape(n, heads, 256)
        turned = rope(q[..., 192:], pos, base)
        # wk_b [heads][512][192]: the query's plain part taken into the latent's space
        absorbed = np.einsum("nhi,hli->nhl", q[..., :192], self.w(p + "k_b.weight"), optimize=True)
        kv = self.mul(p + "kv_a_mqa.weight", x)
        latent = rms_norm(kv[:, :512], self.eps) * self.w(p + "kv_a_norm.weight")
        turned_key = rope(kv[:, 512:], pos, base)
        sinks, up = self.w(p + "sinks.weight"), self.w(p + "v_b.weight")            # up [heads][256][512]
        picks = None
        if not self.window[il]:
            picks = self.pools(il, x, qr, pos, base)
            keep(f"picks.{il}", lambda: np.stack([np.pad(r, (0, 511 - len(r)), constant_values=-1) for r in picks]))

        def rows(s: slice):
            out = np.empty((s.stop - s.start, heads, 256), F)
            for r in range(s.start, s.stop):
                if picks is None:
                    at = np.arange(max(0, r - self.meta("attention.sliding_window") + 1), r + 1)
                else:
                    own = r // self.kPool * self.kPool
                    at = np.concatenate([(picks[r][:, None] * self.kPool + np.arange(self.kPool)).ravel(), np.arange(own, r + 1)])
                score = (absorbed[r] @ latent[at].T + turned[r] @ turned_key[at].T) * F(1 / 16)
                top = np.maximum(score.max(-1), sinks)[:, None]
                score = np.exp(score - top)
                score /= score.sum(-1, keepdims=True) + np.exp(sinks[:, None] - top)
                out[r - s.start] = np.einsum("hvl,hl->hv", up, score @ latent[at])
            return out
        value = self.over(rows, n).reshape(n, -1)
        value *= sigmoid(self.mul(p + "gate.weight", x))
        return rms_norm(self.mul(p + "output.weight", value), self.eps) * self.w(f"blk.{il}.post_attention_norm.weight")

    def feed(self, p: str, x: np.ndarray, suffix: str = "") -> np.ndarray:
        inner = silu(self.mul(f"{p}gate{suffix}.weight", x)) * self.mul(f"{p}up{suffix}.weight", x)
        return self.mul(f"{p}down{suffix}.weight", inner)

    def experts(self, il: int, x: np.ndarray, keep) -> np.ndarray:
        p, n = f"blk.{il}.ffn_", len(x)
        prob = sigmoid(self.mul(p + "gate_inp.weight", x))
        chosen = np.argsort(-(prob + self.w(f"blk.{il}.exp_probs_b.bias")), -1, kind="stable")[:, :self.meta("expert_used_count")]
        weight = np.take_along_axis(prob, chosen, -1)
        weight = weight / np.maximum(weight.sum(-1, keepdims=True), F(6.103515625e-5)) * F(self.meta("expert_weights_scale"))
        keep(f"experts.{il}", lambda: chosen)
        keep(f"weights.{il}", lambda: weight)
        routed = self.mul(p + "routed_down.weight", x)
        clamp = F(self.meta("swiglu_clamp_exp")[il])

        def expert(e: int):
            row, slot = np.nonzero(chosen == e)
            if not len(row):
                return None
            size = routed.shape[1]
            gate, up, down = (self.w.rows(f"{p}{k}_exps.weight", e * size, size).T for k in ("gate", "up", "down"))
            y = routed[row]
            y = (np.minimum(silu(y @ gate), clamp) * np.clip(y @ up, -clamp, clamp)) @ down
            return row, slot, y * weight[row, slot][:, None]
        # a row's experts are added in the order it chose them, so the sum does not depend on the threads
        parts = np.zeros((n, chosen.shape[1], routed.shape[1]), F)
        for found in self.pool.map(expert, range(self.meta("expert_count"))):
            if found:
                parts[found[0], found[1]] = found[2]
        return self.mul(p + "routed_up.weight", parts.sum(1)) + self.feed(p, x, "_shexp")

    # ---- the model -------------------------------------------------------------------------------------------------
    def run(self, ids: np.ndarray, keep=lambda name, value: None, layers: int | None = None, pictures=()) -> np.ndarray:
        """logits [rows][vocabulary]; keep(name, make) is offered every state. With `layers`, the streams after them. A picture:
        (at, columns, rows [][width])."""
        ids = np.asarray(ids, np.int64)
        pos = positions(len(ids), pictures)
        embedding = np.stack([self.w.rows("token_embd.weight", int(i), 1)[0] for i in ids])
        for at, _, rows in pictures:
            embedding[at:at + len(rows)] = rows
        streams = np.repeat(embedding[:, None], 4, 1)
        for il in range(self.layers if layers is None else layers):
            p = f"blk.{il}."
            if il in self.engram_layers:
                streams = self.engram(il, ids, streams, pictures)
            cur, post = self.hyper(p + "hc_attn", streams)
            cur = self.attention(il, rms_norm(cur, self.eps) * self.w(p + "attn_norm.weight"), pos, keep)
            keep(f"attn.{il}", lambda: cur)
            streams = streams + post[..., None] * cur[:, None]
            cur, post = self.hyper(p + "hc_ffn", streams)
            cur = rms_norm(cur, self.eps) * self.w(p + "ffn_norm.weight")
            cur = self.feed(p + "ffn_", cur) if il < self.meta("leading_dense_block_count") else self.experts(il, cur, keep)
            cur = rms_norm(cur, self.eps) * self.w(p + "post_ffw_norm.weight")
            keep(f"ffn.{il}", lambda: cur)
            streams = streams + post[..., None] * cur[:, None]
            keep(f"streams.{il}", lambda: streams)
        if layers is not None:
            return streams
        hidden = rms_norm(self.hyper("output_hc", streams)[0], self.eps) * self.w("output_norm.weight")
        keep("hidden", lambda: hidden)
        return self.mul("output.weight", hidden)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=pathlib.Path)
    ap.add_argument("engram", type=pathlib.Path)
    ap.add_argument("ids", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--rows", type=int, help="only the first rows of IDS")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--picture", nargs=3, action="append", default=[], metavar=("ROWS", "AT", "COLUMNS"))
    ap.add_argument("--keep", default="^$", help="states to write, a regular expression over their names")
    a = ap.parse_args()
    ids, kept = np.fromfile(a.ids, "<i4")[:a.rows], {}

    def keep(name, make):
        if re.search(a.keep, name):
            kept[name] = np.array(make())
        if name.startswith("streams."):
            print(name, flush=True)
    reference = Reference(a.model, a.engram, a.threads)
    pictures = [(int(at), int(columns), np.fromfile(rows, "<f4").reshape(-1, reference.width)) for rows, at, columns in a.picture]
    logits = reference.run(ids, keep, pictures=pictures)
    np.savez(a.out.with_suffix(".npz"), ids=ids.astype(np.int32), logits=logits, **kept)


if __name__ == "__main__":
    main()
