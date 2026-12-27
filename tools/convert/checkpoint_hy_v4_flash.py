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


class Plan:
    """The pack's tensors in the order they are written."""

    def __init__(self, w: N.Weights):
        self.w, self.g = w, widths(w.metadata)
        self.tensors: dict[str, N.Tensor] = {}
        self.used: set[str] = set()                        # the GGUF's tensors that have a place
        g = self.g
        E, V, QA, KV, R, D, VD, M, F_ = (g[k] for k in ("E", "V", "QA", "KV", "R", "D", "VD", "M", "F"))
        self._copy("token_embd", BF16, [E, V])
        for l in range(g["L"]):
            b, H = f"blk.{l}.", g["heads"][l]
            for half in ("attn", "ffn"):
                self._streams(b + f"hc_{half}", 2 * g["S"])
            for to, name in (("attn_norm", "attn_norm"), ("attn_post_norm", "post_attention_norm"), ("ffn_norm", "ffn_norm"), ("ffn_post_norm", "post_ffw_norm")):
                self._copy(b + to, F32, [E], b + name)
            self._bf16(b + "q_a", b + "attn_q_a", QA, E)
            self._copy(b + "q_a_norm", F32, [QA], b + "attn_q_a_norm")
            self._bf16(b + "kv_a", b + "attn_kv_a_mqa", KV + R, E)
            self._copy(b + "kv_a_norm", F32, [KV], b + "attn_kv_a_norm")
            self._tiles(b + "q_b", b + "attn_q_b", H * D, QA)
            self._bf16(b + "k_b", b + "attn_k_b", KV, D - R, H)
            self._bf16(b + "v_b", b + "attn_v_b", VD, KV, H)
            self._copy(b + "sinks", F32, [H], b + "attn_sinks")
            self._tiles(b + "attn_gate", b + "attn_gate", H * VD, E)
            for c in range(CARDS):
                self._tiles(b + f"attn_out.{c}", b + "attn_output", E, H * VD, card=c)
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
        left = sorted(set(w.at) - self.used)
        if left:
            raise S.ConvertError(f"{w.path}: {left[0]} has no place in the pack ({len(left)} tensors)")

    def types(self) -> dict:
        """The quantized matrices' types by layer, as meta names them."""
        L, dense = self.g["L"], self.g["dense"]
        return {role.partition(".")[0]: [F.NAME[self.tensors[f"blk.{l}.{role}"].type_id - TILES] for l in range(first, L)]
                for role, first in (("attn_gate", 0), ("attn_out.0", 0), ("expert_in.0", dense), ("expert_out.0", dense))}

    # ---------------------------------------------------------------- what the tensors are made of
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

    def _blocks(self, name: str, experts: int, n_rows: int, n_cols: int, size: int) -> np.ndarray:
        """[experts][rows][blocks of 256 columns][their bytes] of the GGUF"""
        return self._raw(name).reshape(experts, n_rows, n_cols // WIDE, size)

    def _tiles(self, to: str, name: str, n_rows: int, n_cols: int, experts: int = 1, card: int | None = None) -> None:
        """A quantized matrix in tiles, whole or a card's half of its columns; `experts` of them one after another."""
        ty = self._need(name, [n_cols, n_rows] + ([experts] if experts > 1 else []), F.BYTES)
        size, blocks = F.BYTES[ty], n_cols // WIDE // (1 if card is None else CARDS)

        def make():
            b = self._blocks(name, experts, n_rows, n_cols, size)
            b = b if card is None else b[:, :, card * blocks:(card + 1) * blocks]
            return F.pack(ty, np.ascontiguousarray(b).reshape(experts * n_rows, blocks, size))
        shape = [blocks * WIDE, n_rows] + ([experts] if experts > 1 else [])
        self.tensors[to] = N.Tensor(TILES + ty, shape, experts * n_rows * blocks * size, make)

    def _pair(self, to: str, gate: str, up: str, n_rows: int, n_cols: int, experts: int = 1, card: int | None = None) -> None:
        """The two projections of one input that a row of a SwiGLU multiplies, tile by tile, whole or a card's half of their rows."""
        shape = [n_cols, n_rows] + ([experts] if experts > 1 else [])
        ty = self._need(gate, shape, F.BYTES)
        if self._need(up, shape, F.BYTES) != ty:
            raise S.ConvertError(f"{gate} and {up}: two types")
        size, blocks, rows = F.BYTES[ty], n_cols // WIDE, n_rows if card is None else n_rows // CARDS

        def make():
            out = np.empty((experts, rows // TILE, 2, blocks, TILE * size), np.uint8)
            for i, name in enumerate((gate, up)):
                b = self._blocks(name, experts, n_rows, n_cols, size)
                b = b if card is None else b[:, card * rows:(card + 1) * rows]
                out[:, :, i] = F.pack(ty, np.ascontiguousarray(b).reshape(experts * rows, blocks, size)).reshape(experts, rows // TILE, blocks, TILE * size)
            return out
        self.tensors[to] = N.Tensor(TILES + ty, [n_cols, 2 * rows] + shape[2:], 2 * experts * rows * blocks * size, make)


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
        kv = model_kv(w, a.name or w.metadata.get("general.name") or "Hy4.1-flash")
        sums = N.read_sums(a.sums) if a.sums else {}
        sources = []
        for p in w.files + ([pathlib.Path(a.mmproj)] if a.mmproj else []):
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
        t, names = time.time(), list(plan.tensors)
        offs = writer.add_parts("gguf", (plan.tensors[n].part() for n in names), TENSOR_ALIGN)
        job._report("gguf", writer.entries[-1][2], time.time() - t)
        meta = {
            "format": "granite", "version": 2, "name": kv["general.name"], "arch": ARCH, "converter": {"tool": "tools/convert/convert.py"},
            "sources": sources, "gguf_kv": kv,
            "tensors": {n: {"type": type_name(x.type_id), "type_id": x.type_id, "shape": x.shape, "bytes": x.bytes, "offset": off}
                        for (n, x), off in zip(plan.tensors.items(), offs)},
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
