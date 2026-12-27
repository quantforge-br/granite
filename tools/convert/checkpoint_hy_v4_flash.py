"""Tencent's Hy4.1-flash in a GGUF with a type a tensor (ISTA-DASLab's GSQ-RCO files) -> the hy_v4_flash .granite pack
(tools/convert/convert.py --checkpoint DIR --gguf FILE).

The weights are the GGUF's, bit for bit: a matrix's blocks change place, to the order the products' lanes read them, and
nothing else. Its quantized blocks go to tiles of 16 rows by 256 columns (iq_frag.py), its BF16 matrices to units of 32 rows
by 16 columns (units32.pack_bf16). The router, which GGUF holds as FP32, has only values that BF16 holds too: it is written
as BF16, and one that is not such a value stops the conversion. The settings, the tokenizer and the chat template are the
GGUF's as well; DIR, the release's directory, gives the config.json, the tokenizer.json and the chat template that the file has
to agree with.

A matrix that the cards share by rows is written whole, since a card's rows are one range of it; one they share by columns,
and the experts, have a part a card, `.0` and `.1`:

  blk.L.q_a, kv_a, q_b, k_b, v_b, attn_gate    whole; q_b, k_b, v_b and attn_gate head after head
  blk.L.attn_out.C                              the columns of a card's half of the heads
  blk.L.expert_in.C                             of each expert, a card's half of the rows of gate and up, a tile of one, then
                                                the tile of the same rows of the other
  blk.L.expert_out.C                            of each expert, a card's half of down's columns
  blk.L.shared_in, shared_out.C                 the shared expert's, the same way
  blk.L.routed_down, routed_up.C, router        into the experts' width, back from it, and the choice of them
  blk.L.ffn_gate, ffn_up, ffn_down.C            the dense layers'
  blk.L.engram_kv.C                             a card's half of the columns of the four keys and of the value
  blk.L.index_*                                 what the sparse layers choose positions with
  output                                        the head, whole
  engram_tokens                                 a token's id among the n-gram table's (the metadata's engram.token_map)

The n-gram table stays a GGUF of its own, which the engine opens beside the pack. --mmproj FILE carries the vision projector,
as it is. --sums FILE is sha256sum's list of the source files: each file read has to match its line. Needs numpy.

--drafter FILE carries the release's DFly2 drafter, a BF16 GGUF (DraftPlan), its tensors as `draft.*`: what makes the latents, k_b, v_b
and the correction's way down stay BF16, and the others become the Q8_0 blocks that llama.cpp makes of them.
"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time

import numpy as np

import checkpoint_nemotron_h as N
import iq_frag as F
import model_sections as S
import units32 as U
from model_file import TENSOR_ALIGN, ModelWriter

ARCH = "hy_v4_flash"
F32, BF16, I32 = N.F32, N.BF16, 26                         # ggml's types
TILES = 1100                                               # plus the ggml type a tile holds (iq_frag.py)
UNITS = N.UNITS + BF16                                     # BF16 in units (units32.py)
WIDE, TILE = 256, 16                                       # a tile's columns and rows
CARDS = 2
TOKEN_MAP = ARCH + ".engram.token_map"
KEYS = 4                                                   # an Engram layer's keys, one a stream; its value follows them
DRAFT = "hy_v4_next_dfly"                                  # the drafter's architecture


def widths(m: dict) -> dict:
    """The model's sizes from the GGUF's metadata; raises when the cards cannot share them in whole tiles."""
    A = ARCH + "."
    try:
        g = dict(L=m[A + "block_count"], E=m[A + "embedding_length"], V=m[A + "vocab_size"], FF=m[A + "feed_forward_length"],
                 dense=m[A + "leading_dense_block_count"], heads=list(m[A + "attention.head_count"]), QA=m[A + "attention.q_lora_rank"],
                 KV=m[A + "attention.kv_lora_rank"], R=m[A + "rope.dimension_count"], D=m[A + "attention.key_length_mla"],
                 VD=m[A + "attention.value_length_mla"], window=[bool(x) for x in m[A + "attention.sliding_window_pattern"]],
                 X=m[A + "expert_count"], F=m[A + "expert_feed_forward_length"], M=m[A + "expert_latent_length"],
                 S=m[A + "hyper_connection.count"], IH=m[A + "attention.indexer.head_count"], ID=m[A + "attention.indexer.key_length"],
                 pool=m[A + "attention.indexer.kpool"], engram=list(m[A + "ple.layers"]), order=m[A + "ple.ngram_size"],
                 grams=m[A + "ple.heads_per_ngram"], T=m[A + "embedding_length_per_layer_input"])
    except KeyError as e:
        raise S.ConvertError(f"the GGUF's metadata has no {e}") from None
    tiles = [n % (CARDS * WIDE) for n in (g["F"], *(h * g["VD"] for h in g["heads"]))] + [g[k] % WIDE for k in ("E", "QA", "M")]
    units = [g[k] % (CARDS * 32) for k in ("V", "E", "QA", "KV", "R", "M", "FF")] + [g["X"] % 32, g["ID"] % 32, (g["D"] - g["R"]) % 16]
    if any(tiles) or any(units) or len(g["heads"]) != g["L"] or len(g["window"]) != g["L"] or g["S"] != KEYS or g["dense"] < 1:
        raise S.ConvertError("sizes that do not split over two cards in whole tiles")
    return g


class Places:
    """What the tensors of a GGUF become in the pack."""

    def __init__(self, w: N.Weights, g: dict):
        self.w, self.g = w, g
        self.tensors: dict[str, N.Tensor] = {}
        self.used: set[str] = set()                        # the GGUF's tensors that have a place

    def all_placed(self) -> None:
        left = sorted(set(self.w.at) - self.used)
        if left:
            raise S.ConvertError(f"{self.w.path}: {left[0]} has no place in the pack ({len(left)} tensors)")

    def _need(self, name: str, shape, types) -> int:
        self.used.add(name + ".weight")
        return self.w.need(name + ".weight", shape, types)

    def _raw(self, name: str) -> np.ndarray:
        return self.w.raw(name + ".weight")

    def _copy(self, to: str, type_id: int, shape, name: str | None = None, end: str = ".weight") -> None:
        name = (name or to) + end
        self.used.add(name)
        self.w.need(name, shape, (type_id,))
        path, at, size = self.w.place(name)
        if type_id == F32 and not np.all(np.isfinite(self.w.raw(name).view("<f4"))):
            raise S.ConvertError(f"{name}: a value that is not finite")
        self.tensors[to] = N.Tensor(type_id, shape, size, lambda: (path, at, size))

    def _bf16(self, to: str, name: str, n_rows: int, n_cols: int, heads: int = 0, card: int | None = None, rows=None) -> None:
        """A BF16 matrix in units: whole, `heads` of them one after another, a card's half of its columns, or some of its rows."""
        self._need(name, [n_cols, n_rows] + ([heads] if heads else []), (BF16,))
        width = n_cols // CARDS if card is not None else n_cols
        total = len(rows) if rows is not None else n_rows * max(heads, 1)

        def make():
            x = self._raw(name).view("<u2").reshape(n_rows * max(heads, 1), n_cols)
            x = x if rows is None else x[rows]
            return U.pack_bf16(np.ascontiguousarray(x if card is None else x[:, card * width:(card + 1) * width]))
        self.tensors[to] = N.Tensor(UNITS, [width, total], 2 * width * total, make)

    def _type(self, name: str, shape) -> int:
        """The type of the blocks that a matrix has in the pack."""
        return self._need(name, shape, F.BYTES)

    def _blocks(self, name: str, experts: int, n_rows: int, n_cols: int, size: int) -> np.ndarray:
        """[experts][rows][blocks of 256 columns][their bytes] of the GGUF"""
        return self._raw(name).reshape(experts, n_rows, n_cols // WIDE, size)

    def _tiles(self, to: str, name: str, n_rows: int, n_cols: int, experts: int = 1, card: int | None = None) -> None:
        """A quantized matrix in tiles, whole or a card's half of its columns; `experts` of them one after another."""
        ty = self._type(name, [n_cols, n_rows] + ([experts] if experts > 1 else []))
        size, blocks = F.BYTES[ty], n_cols // WIDE // (1 if card is None else CARDS)

        def make():
            b = self._blocks(name, experts, n_rows, n_cols, size)
            b = b if card is None else b[:, :, card * blocks:(card + 1) * blocks]
            return F.pack(ty, np.ascontiguousarray(b).reshape(experts * n_rows, blocks, size))
        shape = [blocks * WIDE, n_rows] + ([experts] if experts > 1 else [])
        self.tensors[to] = N.Tensor(TILES + ty, shape, experts * n_rows * blocks * size, make)

    def _pair(self, to: str, gate: str, up: str, n_rows: int, n_cols: int, experts: int = 1, card: int | None = None, cols: range | None = None) -> None:
        """The two projections of one input that a row of a SwiGLU multiplies, tile by tile, whole, a card's half of their rows or some of
        their columns."""
        shape = [n_cols, n_rows] + ([experts] if experts > 1 else [])
        ty = self._type(gate, shape)
        if self._type(up, shape) != ty:
            raise S.ConvertError(f"{gate} and {up}: two types")
        cols = cols or range(n_cols)
        size, blocks, rows = F.BYTES[ty], len(cols) // WIDE, n_rows if card is None else n_rows // CARDS

        def make():
            out = np.empty((experts, rows // TILE, 2, blocks, TILE * size), np.uint8)
            for i, name in enumerate((gate, up)):
                b = self._blocks(name, experts, n_rows, n_cols, size)
                b = (b if card is None else b[:, card * rows:(card + 1) * rows])[:, :, cols.start // WIDE:cols.stop // WIDE]
                out[:, :, i] = F.pack(ty, np.ascontiguousarray(b).reshape(experts * rows, blocks, size)).reshape(experts, rows // TILE, blocks, TILE * size)
            return out
        self.tensors[to] = N.Tensor(TILES + ty, [len(cols), 2 * rows] + shape[2:], 2 * experts * rows * blocks * size, make)

    def _attention(self, to: str, b: str, H: int) -> None:
        E, QA, KV, R, D, VD = (self.g[k] for k in ("E", "QA", "KV", "R", "D", "VD"))
        self._bf16(to + "q_a", b + "attn_q_a", QA, E)
        self._copy(to + "q_a_norm", F32, [QA], b + "attn_q_a_norm")
        self._bf16(to + "kv_a", b + "attn_kv_a_mqa", KV + R, E)
        self._copy(to + "kv_a_norm", F32, [KV], b + "attn_kv_a_norm")
        self._tiles(to + "q_b", b + "attn_q_b", H * D, QA)
        self._bf16(to + "k_b", b + "attn_k_b", KV, D - R, H)
        self._bf16(to + "v_b", b + "attn_v_b", VD, KV, H)
        self._copy(to + "sinks", F32, [H], b + "attn_sinks")
        self._tiles(to + "attn_gate", b + "attn_gate", H * VD, E)
        for c in range(CARDS):
            self._tiles(to + f"attn_out.{c}", b + "attn_output", E, H * VD, card=c)


class Plan(Places):
    """The model's tensors in the order they are written."""

    def __init__(self, w: N.Weights):
        super().__init__(w, widths(w.metadata))
        g = self.g
        E, V, M, F_ = (g[k] for k in ("E", "V", "M", "F"))
        self._copy("token_embd", BF16, [E, V])
        for l in range(g["L"]):
            b, H = f"blk.{l}.", g["heads"][l]
            for half in ("attn", "ffn"):
                self._streams(b + f"hc_{half}", 2 * g["S"])
            for to, name in (("attn_norm", "attn_norm"), ("attn_post_norm", "post_attention_norm"), ("ffn_norm", "ffn_norm"), ("ffn_post_norm", "post_ffw_norm")):
                self._copy(b + to, F32, [E], b + name)
            self._attention(b, b, H)
            if not g["window"][l]:
                self._indexer(b)
            if l in g["engram"]:
                self._engram(b)
            if l < g["dense"]:
                for name in ("ffn_gate", "ffn_up"):
                    self._bf16(b + name, b + name, g["FF"], E)
                for c in range(CARDS):
                    self._bf16(b + f"ffn_down.{c}", b + "ffn_down", E, g["FF"], card=c)
                continue
            self._router(b)
            self._bf16(b + "routed_down", b + "ffn_routed_down", M, E)
            self._pair(b + "shared_in", b + "ffn_gate_shexp", b + "ffn_up_shexp", F_, E)
            for c in range(CARDS):
                self._bf16(b + f"routed_up.{c}", b + "ffn_routed_up", E, M, card=c)
                self._tiles(b + f"shared_out.{c}", b + "ffn_down_shexp", E, F_, card=c)
                self._pair(b + f"expert_in.{c}", b + "ffn_gate_exps", b + "ffn_up_exps", F_, M, g["X"], card=c)
                self._tiles(b + f"expert_out.{c}", b + "ffn_down_exps", M, F_, g["X"], card=c)
        self._streams("output_hc", g["S"])
        self._copy("output_norm", F32, [E])
        self._tiles("output", "output", V, E)
        self._token_map()
        self.all_placed()

    def types(self) -> dict:
        """The quantized matrices' types by layer, as meta names them."""
        L, dense = self.g["L"], self.g["dense"]
        return {role.partition(".")[0]: [F.NAME[self.tensors[f"blk.{l}.{role}"].type_id - TILES] for l in range(first, L)]
                for role, first in (("attn_gate", 0), ("attn_out.0", 0), ("expert_in.0", dense), ("expert_out.0", dense))}

    def _token_map(self) -> None:
        ids, V = np.asarray(self.w.metadata.get(TOKEN_MAP, []), np.int64), self.g["V"]
        if ids.shape != (V,) or ids.min() < -1 or ids.max() >= 1 << 31:
            raise S.ConvertError(f"{self.w.path}: {TOKEN_MAP} is not an id a token")
        self.tensors["engram_tokens"] = N.Tensor(I32, [V], 4 * V, lambda: ids.astype("<i4"))

    def _streams(self, name: str, mixes: int) -> None:
        """What a hyper-connection mixes the streams with: `mixes` rows over all of them, an offset a row, a scale a group."""
        E, n = self.g["E"], self.g["S"]
        self._copy(name + "_fn", F32, [n * E, mixes])
        self._copy(name + "_base", F32, [mixes])
        self._copy(name + "_scale", F32, [mixes // n])

    def _indexer(self, b: str) -> None:
        g, i, c = self.g, b + "indexer", b + "indexer_compressor"
        self._bf16(b + "index_key", i + ".attn_k", g["ID"], g["E"])
        self._copy(b + "index_key_norm", F32, [g["ID"]], i + ".k_norm")
        self._bf16(b + "index_query", i + ".attn_q_b", g["IH"] * g["ID"], g["QA"])
        self._copy(b + "index_weight", F32, [g["E"], g["IH"]], i + ".proj")
        self._bf16(b + "index_value", c + "_value", g["ID"], g["ID"])
        self._bf16(b + "index_gate", c + "_gate", g["ID"], g["ID"])
        self._copy(b + "index_place", F32, [g["ID"], g["pool"]], c + "_ape")
        self._copy(b + "index_norm", F32, [g["ID"]], c + "_norm")

    def _engram(self, b: str) -> None:
        g, e = self.g, b + "engram_"
        E, cols = g["E"], (g["order"] - 1) * g["grams"]
        half = [np.concatenate([np.arange(v * E + c * E // 2, v * E + (c + 1) * E // 2) for v in range(KEYS + 1)]) for c in range(CARDS)]
        for c in range(CARDS):
            self._bf16(e + f"kv.{c}", e + "kv", (KEYS + 1) * E, cols * g["T"], rows=half[c])
        self._copy(e + "kv_bias", F32, [E, KEYS + 1], e + "kv_b")
        self._copy(e + "row_norm", F32, [g["T"], cols], e + "lookup_norm")
        self._copy(e + "gate", F32, [E, KEYS])
        self._copy(e + "scale", F32, [E, KEYS], e + "hc_scale")
        self._copy(e + "gain", F32, [E], e + "pre_gamma")

    def _router(self, b: str) -> None:
        g, name = self.g, b + "ffn_gate_inp"
        self._need(name, [g["E"], g["X"]], (F32,))

        def make():
            bits = self._raw(name).view("<u4")
            if np.any(bits & 0xffff):
                raise S.ConvertError(f"{name}: a value that BF16 does not hold")
            return U.pack_bf16((bits >> 16).astype("<u2").reshape(g["X"], g["E"]))
        self.tensors[b + "router"] = N.Tensor(UNITS, [g["E"], g["X"]], 2 * g["E"] * g["X"], make)
        self._copy(b + "router_bias", F32, [g["X"]], b + "exp_probs_b", ".bias")

class DraftPlan(Places):
    """The drafter's tensors, `draft.*`, which work on the model `g` with the metadata `m`:

      blk.D.*                               a layer: its attention as the model's; its block's ffn_in, gate and up tile by tile, and
                                            ffn_out.C, a card's half of the columns
      fuse                                  into the block's first rows, from the last token's embedding and the model's last state
      correct_state, correct_token          the correction's gate and up, tile by tile: the columns of a row's state, and those of the
                                            embedding of the token before it
      correct_down.C                        a card's half of its columns
      correct_out                           a token's row of 128 columns; a tile has 32 rows, the second 16 in place of columns 128 .. 255
    """

    def __init__(self, w: N.Weights, g: dict, m: dict):
        super().__init__(w, g)
        self.kv = draft_kv(w, g, m)
        E, V, FF, R = g["E"], g["V"], self.kv[DRAFT + ".feed_forward_length"], self.kv[DRAFT + ".logit_correction_rank"]
        for l in range(self.kv[DRAFT + ".block_count"]):
            b, to = f"blk.{l}.", f"draft.blk.{l}."
            for norm, name in (("attn_norm", "attn_norm"), ("attn_post_norm", "post_attention_norm"), ("ffn_norm", "ffn_norm")):
                self._copy(to + norm, F32, [E], b + name)
            self._attention(to, b, self.kv[DRAFT + ".attention.head_count"])
            self._pair(to + "ffn_in", b + "ffn_gate", b + "ffn_up", FF, E)
            for c in range(CARDS):
                self._tiles(to + f"ffn_out.{c}", b + "ffn_down", E, FF, card=c)
        f, c_ = "dfly_fusion_", "dfly_correction_"
        self._copy("draft.fuse_token_norm", F32, [E], f + "enorm")
        self._copy("draft.fuse_state_norm", F32, [E], f + "hnorm")
        self._tiles("draft.fuse", f + "eh", E, 2 * E)
        for i, name in enumerate(("gate", "gate1", "gate2")):
            self._copy(f"draft.fuse_gate.{i}", F32, [E], f + name)
        self._copy("draft.output_norm", F32, [E], "output_norm")
        self._copy("draft.correct_state_norm", F32, [E], c_ + "hnorm")
        self._copy("draft.correct_token_norm", F32, [E], c_ + "enorm")
        self._pair("draft.correct_state", c_ + "gate", c_ + "up", E, 2 * E, cols=range(E))
        self._pair("draft.correct_token", c_ + "gate", c_ + "up", E, 2 * E, cols=range(E, 2 * E))
        for c in range(CARDS):
            self._bf16(f"draft.correct_down.{c}", c_ + "down", R, E, card=c)
        self._correct_out(c_ + "out", V, R)
        self._copy("draft.correct_scale", F32, [self.kv[DRAFT + ".block_size"] - 1], c_ + "scale")
        self._copy("draft.confidence", F32, [E + R], "dfly_confidence")
        self._copy("draft.confidence_bias", F32, [1], "dfly_confidence", ".bias")
        self.all_placed()

    def _type(self, name: str, shape) -> int:
        self._need(name, shape, (BF16,))
        return F.Q8_0

    def _blocks(self, name: str, experts: int, n_rows: int, n_cols: int, size: int) -> np.ndarray:
        return q8_0(self._raw(name).view("<u2").reshape(-1, n_cols)).reshape(experts, n_rows, n_cols // WIDE, size)

    def _correct_out(self, name: str, n_rows: int, n_cols: int) -> None:
        self._type(name, [n_cols, n_rows])
        size = F.BYTES[F.Q8_0]

        def make():
            b = q8_0(self._raw(name).view("<u2").reshape(n_rows, n_cols)).reshape(n_rows // 32, 2, TILE, size // 2)
            return F.pack(F.Q8_0, np.ascontiguousarray(b.transpose(0, 2, 1, 3)).reshape(n_rows // 2, 1, size))
        self.tensors["draft.correct_out"] = N.Tensor(TILES + F.Q8_0, [n_cols, n_rows], n_rows // 2 * size, make)


def q8_0(x: np.ndarray) -> np.ndarray:
    """[rows][columns] BF16 -> [rows][columns / 32][34] bytes, as llama.cpp's quantize_row_q8_0_ref makes them."""
    v = (x.astype(np.uint32) << 16).view(np.float32).reshape(x.shape[0], -1, 32)
    d = np.abs(v).max(-1, keepdims=True) / np.float32(127)
    with np.errstate(divide="ignore"):
        y = v * np.where(d > 0, np.float32(1) / d, np.float32(0))
    size = np.abs(y)
    near = np.floor(size)
    near += size - near >= np.float32(0.5)                 # a half goes away from zero
    out = np.empty(v.shape[:2] + (34,), np.uint8)
    out[..., :2] = d.astype("<f2").view(np.uint8).reshape(v.shape[:2] + (2,))
    out[..., 2:] = np.copysign(near, y).astype(np.int8).view(np.uint8)
    return out


def draft_kv(w: N.Weights, g: dict, m: dict) -> dict:
    """The drafter's settings; raises when it is not one that the engine runs, or not one for this model."""
    d, A = w.metadata, DRAFT + "."
    if d.get("general.architecture") != DRAFT:
        raise S.ConvertError(f"{w.path}: architecture {d.get('general.architecture')!r}, not {DRAFT}")
    mine = {k: d.get(A + k) for k in ("schema_version", "mtp_fusion", "rope_layout", "has_confidence_head", "attention.causal")}
    if mine != {"schema_version": 2, "mtp_fusion": "fuse012", "rope_layout": "norm_adjacent", "has_confidence_head": True, "attention.causal": True}:
        raise S.ConvertError(f"{w.path}: a drafter of another form ({mine})")
    same = {"embedding_length": g["E"], "attention.q_lora_rank": g["QA"], "attention.kv_lora_rank": g["KV"], "attention.key_length_mla": g["D"],
            "attention.value_length_mla": g["VD"], "rope.dimension_count": g["R"], "rope.freq_base": m.get(ARCH + ".rope.freq_base"),
            "attention.layer_norm_rms_epsilon": m.get(ARCH + ".attention.layer_norm_rms_epsilon"), "target_index_top_k": m.get(ARCH + ".attention.indexer.top_k")}
    for k, v in same.items():
        if v is None or d.get(A + k) != v:
            raise S.ConvertError(f"{w.path}: {k} is {d.get(A + k)!r}, the model's {v!r}")
    layers, H, FF, R = list(d.get(A + "target_kv_layers") or []), d.get(A + "attention.head_count"), d.get(A + "feed_forward_length"), d.get(A + "logit_correction_rank")
    if (len(layers) != d.get(A + "block_count") or layers != sorted(set(layers)) or list(d.get(A + "target_index_layers") or []) != layers
            or not all(0 <= l < g["L"] and not g["window"][l] and g["heads"][l] == H for l in layers)):
        raise S.ConvertError(f"{w.path}: its layers do not read ones of the model that choose positions ({layers})")
    if FF % (CARDS * WIDE) or R != WIDE // 2 or g["V"] % (32 * CARDS):
        raise S.ConvertError(f"{w.path}: sizes that do not split over two cards in whole tiles")
    mask = d.get("tokenizer.ggml.mask_token_id")
    if d.get("tokenizer.ggml.tokens") != m.get("tokenizer.ggml.tokens") or mask is None or not 0 <= mask < g["V"]:
        raise S.ConvertError(f"{w.path}: a vocabulary other than the model's, or no mask token")
    return {k: v for k, v in d.items() if k.startswith(A)} | {A + "mask_token_id": mask}


def model_kv(w: N.Weights, name: str) -> dict:
    """The GGUF's own keys for the model, the tokenizer and the sampling defaults."""
    keep = (ARCH + ".", "tokenizer.", "general.architecture", "general.type", "general.license", "general.sampling.")
    kv = {k: v for k, v in w.metadata.items() if k.startswith(keep) and k != TOKEN_MAP}
    kv["general.name"] = name
    kv["general.quantization_version"] = 2
    return kv


def check_release(d: pathlib.Path, w: N.Weights, g: dict) -> dict:
    """The GGUF is of the release's model: its config.json, which is returned, its vocabulary and its chat template."""
    whole = json.loads((d / "config.json").read_text(encoding="utf-8"))
    c, m = whole.get("text_config", whole), w.metadata
    want = {"num_hidden_layers": g["L"], "hidden_size": g["E"], "vocab_size": g["V"], "intermediate_size": g["FF"], "first_k_dense_replace": g["dense"],
            "q_lora_rank": g["QA"], "kv_lora_rank": g["KV"], "qk_head_dim": g["D"], "qk_rope_head_dim": g["R"], "v_head_dim": g["VD"],
            "n_routed_experts": g["X"], "moe_intermediate_size": g["F"], "routed_expert_hidden_size": g["M"], "hc_mult": g["S"],
            "index_n_heads": g["IH"], "index_head_dim": g["ID"], "compressed_indexer_compress_ratio": g["pool"],
            "swa_pattern": [int(x) for x in g["window"]], "engram_layer_ids": [l + 1 for l in g["engram"]], "engram_max_ngram_size": g["order"],
            "engram_n_head_per_ngram": g["grams"]}
    for k, v in want.items():
        if c.get(k) != v:
            raise S.ConvertError(f"{w.path}: the release's {k} is {c.get(k)!r}, the GGUF's {v!r}")
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tokens = m.get("tokenizer.ggml.tokens") or []
    theirs = {int(i): t for t, i in tj["model"]["vocab"].items()} | {int(a["id"]): a["content"] for a in tj.get("added_tokens", [])}
    if len(tokens) != g["V"] or any(i >= len(tokens) or tokens[i] != t for i, t in theirs.items()):
        raise S.ConvertError(f"{w.path}: a vocabulary other than the release's")
    if m.get("tokenizer.chat_template") != (d / "chat_template.jinja").read_text(encoding="utf-8"):
        raise S.ConvertError(f"{w.path}: a chat template other than the release's")
    return whole


def build(a, Job, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    partial = pathlib.Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        w = N.Weights(a.gguf)
        if w.metadata.get("general.architecture") != ARCH:
            raise S.ConvertError(f"{a.gguf}: architecture {w.metadata.get('general.architecture')!r}, not {ARCH}")
        plan = Plan(w)
        config = check_release(pathlib.Path(a.checkpoint), w, plan.g)
        kv, tensors = model_kv(w, a.name or w.metadata.get("general.name") or "Hy4.1-flash"), dict(plan.tensors)
        drafter = N.Weights(a.drafter) if a.drafter else None
        if drafter:
            draft = DraftPlan(drafter, plan.g, w.metadata)
            kv |= draft.kv
            tensors |= draft.tensors
        sums = N.read_sums(a.sums) if a.sums else {}
        sources = []
        for p in w.files + (drafter.files if drafter else []) + ([pathlib.Path(a.mmproj)] if a.mmproj else []):
            digest = N.file_sha256(p)
            if a.sums and sums.get(p.name) != digest:
                raise S.ConvertError(f"{p}: SHA-256 {digest}, {a.sums} has {sums.get(p.name)}")
            sources.append({"path": p.name, "size": p.stat().st_size, "sha256": digest})
    except (S.ConvertError, OSError, KeyError) as e:
        die(str(e))
    partial.unlink(missing_ok=True)
    writer = ModelWriter(str(partial))
    job, ok = Job(writer), False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
        if a.mmproj:
            job.file("vision/mmproj", a.mmproj)
        t = time.time()
        offs = writer.add_parts("gguf", (x.part() for x in tensors.values()), TENSOR_ALIGN)
        job._report("gguf", writer.entries[-1][2], time.time() - t)
        meta = {
            "format": "granite", "version": 2, "name": kv["general.name"], "arch": ARCH, "converter": {"tool": "tools/convert/convert.py"},
            "sources": sources, "gguf_kv": kv,
            "tensors": {n: {"type": type_name(x.type_id), "type_id": x.type_id, "shape": x.shape, "bytes": x.bytes, "offset": off}
                        for (n, x), off in zip(tensors.items(), offs)},
            "license": {"name": kv.get("general.license.name") or kv.get("general.license") or ""}, "hf_config": config,
            "checkpoint": {
                "types": plan.types(),
                "weights": "the GGUF's blocks as stored, in tiles of 16 rows by 256 columns, its BF16 matrices in units of 32 rows by 16 columns; the "
                           "router's FP32 values as the BF16 ones they are"},
        }
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        writer.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                writer.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def type_name(type_id: int) -> str:
    return N.TYPE_NAME.get(type_id) or ("I32" if type_id == I32 else "") or F.NAME[type_id - TILES] + "_TILES"
