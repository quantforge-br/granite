"""NVIDIA's Nemotron Cascade 3 30B A3B with 5-bit experts -> the nemotron_h .granite pack (tools/convert/convert.py
--checkpoint DIR --trunk BF16.gguf --gguf EXPERTS.gguf).

DIR holds the release's config.json, tokenizer files and chat template: no weights are read from it. The routed experts
come from a GGUF whose `ffn_up_exps` are Q5_0 and `ffn_down_exps` Q5_1 or Q5_0, block for block: every code, scale and
offset stays, in the order the products' lanes read them (units32.py). Everything else comes from a BF16 GGUF of the
same model: the Mamba-2 projections and the token embedding stay BF16, the shared expert, the attention and the output
head are rounded once to Q8_0 as ggml rounds them, and the norms, the router and the recurrence's own vectors are FP32.

Every projection is written as the two cards' shares of tensor parallelism, `.0` and `.1`:

  blk.L.ssm_in.C      a card's four of the eight state groups: 2048 gate rows, 2048 input rows, 512 rows of B, 512 of C,
                      32 of dt; its channels of the convolution (ssm_conv.C [channels][4 taps], ssm_conv_bias.C), heads
                      (ssm_a.C, ssm_d.C, ssm_dt_bias.C) and norm (ssm_norm.C) follow the same groups
  blk.L.ssm_out.C     the groups' 2048 columns of every row
  blk.L.up.C, down.C  half of the hidden rows of each of the 128 experts, expert after expert; shared_up.C, shared_down.C
  blk.L.attn_in.C     a card's 16 query heads, then its key and its value head; attn_out.C, its heads' columns
  output.C            half of the vocabulary
  token_embd, output_norm, blk.L.norm, blk.L.router, blk.L.router_bias are whole, for both cards

--sums FILE is sha256sum's list of the source files: each weight file read has to match its line. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S
import units32 as U
from gguf_reader import GGUFFile, TensorInfo
from model_file import TENSOR_ALIGN, ModelWriter, Stream

ARCH = "nemotron_h"
MODEL_TYPE = "nemotron_h"
F32, BF16 = 0, 30                                          # ggml's types
UNITS = 1200                                               # plus the ggml type a unit holds (units32.py)
TYPE_NAME = {F32: "F32", BF16: "BF16", UNITS + U.Q5_0: "Q5_0_UNITS", UNITS + U.Q5_1: "Q5_1_UNITS", UNITS + U.Q8_0: "Q8_0_UNITS",
             UNITS + BF16: "BF16_UNITS"}
CARDS = 2
CHUNK = 64 << 20
# Mistral's Tekken split with one digit a piece, as the release's tokenizer.json carries it
SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
         r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SAMPLING = {"temp": 1.0, "top_p": 0.95}                    # what the model card recommends; the release states no defaults


class Settings:
    """The release's directory, as checkpoint.py's helpers read it."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        self.config = self.text = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))


class Weights:
    """The tensors of a GGUF, all of its parts when it is split."""

    def __init__(self, path):
        path = pathlib.Path(path)
        m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", path.name)
        self.files = [path.with_name(f"{m[1]}-{i:05d}-of-{m[2]}.gguf") for i in range(1, int(m[2]) + 1)] if m else [path]
        self.at: dict[str, tuple[GGUFFile, TensorInfo]] = {}
        for p in self.files:
            if not p.is_file():
                raise S.ConvertError(f"{p} not found")
            try:
                f = GGUFFile(p)
            except ValueError as e:
                raise S.ConvertError(str(e)) from None
            size = p.stat().st_size
            for t in f.tensors:
                n = t.expected_bytes()
                if t.name in self.at or n is None or f.data_start + t.offset + n > size:
                    raise S.ConvertError(f"{p}: {t.name} is there twice, of a type not read here, or past the file's end")
                self.at[t.name] = (f, t)
        self.metadata = self.at[next(iter(self.at))][0].metadata if self.at else {}
        self.path = path

    def need(self, name: str, shape, types) -> int:
        """The type of a tensor that has to have `shape` (GGUF's order, ones at its end left out) and one of `types`."""
        if name not in self.at:
            raise S.ConvertError(f"{self.path}: no tensor {name}")
        _, t = self.at[name]
        have, want = list(t.shape), [int(d) for d in shape]
        while len(have) > len(want) and have[-1] == 1:
            have.pop()
        if have != want or t.type_id not in types:
            raise S.ConvertError(f"{self.path}: {name} is {t.type_name} {t.shape}, not of a type and shape this pack takes")
        return t.type_id

    def raw(self, name: str) -> np.ndarray:
        f, t = self.at[name]
        return np.memmap(f.path, np.uint8, "r", f.data_start + t.offset, t.expected_bytes())

    def place(self, name: str) -> tuple[str, int, int]:
        f, t = self.at[name]
        return str(f.path), f.data_start + t.offset, t.expected_bytes()


class Tensor:
    """One pack tensor: its type, its shape in GGUF order (innermost first), its size and what yields its bytes."""

    def __init__(self, type_id: int, shape, nbytes: int, make):
        self.type_id, self.shape, self.bytes, self.make = type_id, [int(d) for d in shape], int(nbytes), make

    def part(self):
        made = self.make()
        if isinstance(made, tuple):
            return made                                   # (path, offset, size): copied as stored
        data = memoryview(np.ascontiguousarray(made)).cast("B")
        if len(data) != self.bytes:
            raise S.ConvertError(f"a tensor of {len(data)} bytes, expected {self.bytes}")
        return Stream(self.bytes, (data[i:i + CHUNK] for i in range(0, self.bytes, CHUNK)))


def widths(c: dict) -> dict:
    """The model's sizes from its config.json; raises when they are not the ones the engine runs."""
    try:
        g = dict(E=c["hidden_size"], V=c["vocab_size"], L=c["num_hidden_layers"], pattern=c["hybrid_override_pattern"],
                 H=c["num_attention_heads"], HK=c["num_key_value_heads"], D=c["head_dim"], X=c["n_routed_experts"],
                 K=c["num_experts_per_tok"], F=c["moe_intermediate_size"], FS=c["moe_shared_expert_intermediate_size"],
                 MH=c["mamba_num_heads"], MD=c["mamba_head_dim"], N=c["ssm_state_size"], G=c["n_groups"], T=c["conv_kernel"])
    except KeyError as e:
        raise S.ConvertError(f"config.json: no {e}") from None
    want = {"model_type": MODEL_TYPE, "mlp_hidden_act": "relu2", "mamba_hidden_act": "silu", "attention_bias": False, "mlp_bias": False,
            "use_bias": False, "mamba_proj_bias": False, "use_conv_bias": True, "norm_topk_prob": True, "tie_word_embeddings": False,
            "n_group": 1, "topk_group": 1, "n_shared_experts": 1, "sliding_window": None}
    for k, v in want.items():
        if c.get(k) != v:
            raise S.ConvertError(f"config.json: {k} is {c.get(k)!r}, this pack takes {v!r}")
    P = g["MH"] * g["MD"]
    whole = [g["H"] * g["D"] // 2, g["HK"] * g["D"] // 2, g["F"] // 2, g["FS"] // 2, P // 2, g["G"] * g["N"] // 2, g["MH"] // 2, g["V"] // 2, g["E"]]
    if len(g["pattern"]) != g["L"] or set(g["pattern"]) - set("ME*") or any(n % 32 for n in whole) or g["HK"] != CARDS or g["G"] % CARDS or \
            g["MH"] % g["G"]:
        raise S.ConvertError("config.json: widths that do not split over two cards in whole units, or an unknown layer pattern")
    return g


class Plan:
    """The pack's tensors in the order they are written."""

    def __init__(self, st: Settings, trunk: Weights, experts: Weights):
        self.g, self.trunk, self.experts = widths(st.config), trunk, experts
        self.tensors: dict[str, Tensor] = {}
        g, t = self.g, trunk
        E, V, X, F, FS, H, D = (g[k] for k in ("E", "V", "X", "F", "FS", "H", "D"))
        P, N, MH, G, T = g["MH"] * g["MD"], g["N"], g["MH"], g["G"], g["T"]
        t.need("token_embd.weight", [E, V], (BF16,))
        self.tensors["token_embd"] = Tensor(BF16, [E, V], 2 * E * V, lambda: t.place("token_embd.weight"))
        for l, kind in enumerate(g["pattern"]):
            b = f"blk.{l}."
            self._f32(b + "norm", b + "attn_norm.weight", [E])
            if kind == "M":
                # z | x | B | C | dt, each the card's share of the groups
                spans = ((0, P), (P, P), (2 * P, G * N), (2 * P + G * N, G * N), (2 * P + 2 * G * N, MH))
                rows = [np.concatenate([np.arange(a + c * n // 2, a + (c + 1) * n // 2) for a, n in spans]) for c in range(CARDS)]
                conv = [np.concatenate([np.arange(a + c * n // 2, a + (c + 1) * n // 2) for a, n in ((0, P), (P, G * N), (P + G * N, G * N))])
                        for c in range(CARDS)]
                whole, channels = 2 * P + 2 * G * N + MH, P + 2 * G * N
                for c in range(CARDS):
                    half = slice(c * MH // 2, (c + 1) * MH // 2)
                    self._bf16(b + f"ssm_in.{c}", b + "ssm_in", whole, E, rows=rows[c])
                    self._bf16(b + f"ssm_out.{c}", b + "ssm_out", E, P, cols=slice(c * P // 2, (c + 1) * P // 2))
                    self._f32(b + f"ssm_conv.{c}", b + "ssm_conv1d.weight", [T, channels], conv[c])
                    self._f32(b + f"ssm_conv_bias.{c}", b + "ssm_conv1d.bias", [channels], conv[c])
                    self._f32(b + f"ssm_a.{c}", b + "ssm_a", [1, MH], half)
                    self._f32(b + f"ssm_d.{c}", b + "ssm_d", [1, MH], half)
                    self._f32(b + f"ssm_dt_bias.{c}", b + "ssm_dt.bias", [MH], half)
                    self._f32(b + f"ssm_norm.{c}", b + "ssm_norm.weight", [P // G, G], slice(c * G // 2, (c + 1) * G // 2))
                if np.any(self._floats(b + "ssm_a") >= 0):
                    raise S.ConvertError(f"{b}ssm_a: a state that does not decay")
            elif kind == "E":
                self._f32(b + "router", b + "ffn_gate_inp.weight", [E, X])
                self._f32(b + "router_bias", b + "exp_probs_b.bias", [X])
                for c in range(CARDS):
                    self._experts(b + f"up.{c}", b + "ffn_up_exps", F, E, (U.Q5_0,), rows=(c * F // 2, F // 2))
                    self._experts(b + f"down.{c}", b + "ffn_down_exps", E, F, (U.Q5_1, U.Q5_0), cols=(c * F // 2, F // 2))
                    self._q8(b + f"shared_up.{c}", [b + "ffn_up_shexp"], FS, E, rows=(c * FS // 2, FS // 2))
                    self._q8(b + f"shared_down.{c}", [b + "ffn_down_shexp"], E, FS, cols=(c * FS // 2, FS // 2))
            else:
                for c in range(CARDS):
                    t.need(b + "attn_q.weight", [E, H * D], (BF16,))
                    self._q8(b + f"attn_in.{c}", [(b + "attn_q", H * D, c * H * D // 2, H * D // 2), (b + "attn_k", CARDS * D, c * D, D),
                                                  (b + "attn_v", CARDS * D, c * D, D)], 0, E)
                    self._q8(b + f"attn_out.{c}", [b + "attn_output"], E, H * D, cols=(c * H * D // 2, H * D // 2))
        self._f32("output_norm", "output_norm.weight", [E])
        for c in range(CARDS):
            self._q8(f"output.{c}", ["output"], V, E, rows=(c * V // 2, V // 2))

    def expert_bits(self) -> dict:
        """The experts' types by layer, as meta names them."""
        types = {UNITS + U.Q5_0: "Q5_0", UNITS + U.Q5_1: "Q5_1"}
        return {w: [types[self.tensors[f"blk.{l}.{w}.0"].type_id] for l, k in enumerate(self.g["pattern"]) if k == "E"] for w in ("up", "down")}

    # ---------------------------------------------------------------- the trunk
    def _floats(self, name: str) -> np.ndarray:
        x = self.trunk.raw(name).view("<f4")
        if not np.all(np.isfinite(x)):
            raise S.ConvertError(f"{name}: a value that is not finite")
        return x

    def _f32(self, to: str, name: str, shape, take=None) -> None:
        """A FP32 tensor whole, or its outermost index `take`."""
        self.trunk.need(name, shape, (F32,))
        x = self._floats(name).reshape(list(reversed(shape)))
        x = x if take is None else x[take]
        self.tensors[to] = Tensor(F32, [d for d in reversed(x.shape) if d > 1], x.size * 4, lambda: np.ascontiguousarray(x))

    def _bits(self, name: str, rows: int, cols: int) -> np.ndarray:
        return self.trunk.raw(name + ".weight").view("<u2").reshape(rows, cols)

    def _bf16(self, to: str, name: str, n_rows: int, n_cols: int, rows=slice(None), cols=slice(None)) -> None:
        self.trunk.need(name + ".weight", [n_cols, n_rows], (BF16,))
        shape = (len(range(n_rows)[rows]) if isinstance(rows, slice) else len(rows), len(range(n_cols)[cols]))
        self.tensors[to] = Tensor(UNITS + BF16, [shape[1], shape[0]], 2 * shape[0] * shape[1],
                                  lambda: U.pack_bf16(np.ascontiguousarray(self._bits(name, n_rows, n_cols)[rows][:, cols])))

    def _q8(self, to: str, parts, n_rows: int, n_cols: int, rows=None, cols=None) -> None:
        """Rows or columns (first, count) of one projection, or several one after another as (name, its rows, first, count)."""
        parts = [p if isinstance(p, tuple) else (p, n_rows, *(rows or (0, n_rows))) for p in parts]
        for name, n, _, _ in parts:
            self.trunk.need(name + ".weight", [n_cols, n], (BF16,))
        total, (first, width) = sum(p[3] for p in parts), cols or (0, n_cols)

        def make():
            x = np.concatenate([self._bits(name, n, n_cols)[a:a + k, first:first + width] for name, n, a, k in parts])
            f = S._bf16_to_f32(x)
            f[np.abs(f) < 1e-30] = 0   # a row the training switched off: a block of denormals has no scale
            blocks = np.frombuffer(S.q8_0(f), np.uint8)
            return U.pack(U.Q8_0, blocks.reshape(total, width // 32, U.BLOCK[U.Q8_0]))
        self.tensors[to] = Tensor(UNITS + U.Q8_0, [width, total], total * (width // 32) * U.BLOCK[U.Q8_0], make)

    # ---------------------------------------------------------------- the routed experts
    def _experts(self, to: str, name: str, n_rows: int, n_cols: int, types, rows=None, cols=None) -> None:
        X = self.g["X"]
        ty = self.experts.need(name + ".weight", [n_cols, n_rows, X], types)
        size, (r0, nr), (c0, nc) = U.BLOCK[ty], rows or (0, n_rows), cols or (0, n_cols)

        def make():
            b = self.experts.raw(name + ".weight").reshape(X, n_rows, n_cols // 32, size)[:, r0:r0 + nr, c0 // 32:(c0 + nc) // 32]
            return U.pack(ty, np.ascontiguousarray(b).reshape(X * nr, nc // 32, size))
        self.tensors[to] = Tensor(UNITS + ty, [nc, nr, X], X * nr * (nc // 32) * size, make)


def model_kv(st: Settings, g: dict, name: str) -> dict:
    c, A = st.config, ARCH + "."
    gen = json.loads((st.dir / "generation_config.json").read_text(encoding="utf-8"))
    card = C.front_matter(st.dir / "README.md")
    kv: dict = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    kv.update({"general.sampling." + k: C.f32(v) for k, v in SAMPLING.items()})
    kv["general.license"] = card.get("license_name") or card.get("license") or ""
    eos = gen["eos_token_id"]
    kv.update({
        A + "block_count": g["L"], A + "block_pattern": g["pattern"], A + "context_length": int(c["max_position_embeddings"]),
        A + "embedding_length": g["E"], A + "vocab_size": g["V"], A + "norm_epsilon": C.f32(c["norm_eps"]),
        A + "attention.head_count": g["H"], A + "attention.head_count_kv": g["HK"], A + "attention.key_length": g["D"],
        A + "expert_count": g["X"], A + "expert_used_count": g["K"], A + "expert_feed_forward_length": g["F"],
        A + "expert_shared_feed_forward_length": g["FS"], A + "expert_weights_scale": C.f32(c["routed_scaling_factor"]),
        A + "ssm.head_count": g["MH"], A + "ssm.head_length": g["MD"], A + "ssm.state_size": g["N"], A + "ssm.group_count": g["G"],
        A + "ssm.conv_kernel": g["T"], A + "eos_token_ids": [int(x) for x in (eos if isinstance(eos, list) else [eos])],
        "general.quantization_version": 2,
    })
    kv.update(C.tokenizer_kv(st, ARCH, SPLIT))
    return kv


def check_gguf(w: Weights, g: dict, tokens) -> None:
    """The GGUF is of the model the settings describe."""
    m, A = w.metadata, "nemotron_h_moe."
    want = {"general.architecture": "nemotron_h_moe", A + "block_count": g["L"], A + "embedding_length": g["E"], A + "expert_count": g["X"],
            A + "expert_used_count": g["K"]}
    for k, v in want.items():
        if m.get(k) != v:
            raise S.ConvertError(f"{w.path}: {k} is {m.get(k)!r}, the release's {v!r}")
    if m.get("tokenizer.ggml.tokens") not in (None, list(tokens)):
        raise S.ConvertError(f"{w.path}: a vocabulary other than the release's")


def file_sha256(path: pathlib.Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_sums(path) -> dict[str, str]:
    out = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        digest, _, name = line.strip().partition(" ")
        if re.fullmatch(r"[0-9a-f]{64}", digest) and name.strip():
            out[pathlib.PurePath(name.strip().lstrip("*")).name] = digest
    return out


def build(a, Job, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    partial = pathlib.Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        st, trunk, experts = Settings(a.checkpoint), Weights(a.trunk), Weights(a.gguf)
        plan = Plan(st, trunk, experts)
        kv = model_kv(st, plan.g, a.name or "Nemotron Cascade 3 30B A3B Q5")
        for w in (trunk, experts):
            check_gguf(w, plan.g, kv["tokenizer.ggml.tokens"])
        files = trunk.files + experts.files
        sums = read_sums(a.sums) if a.sums else {}
        sources = []
        for p in files:
            digest = file_sha256(p)
            if a.sums and sums.get(p.name) != digest:
                raise S.ConvertError(f"{p}: SHA-256 {digest}, {a.sums} has {sums.get(p.name)}")
            sources.append({"path": p.name, "size": p.stat().st_size, "sha256": digest})
    except (S.ConvertError, OSError, KeyError) as e:
        die(str(e))
    partial.unlink(missing_ok=True)
    w = ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
        t = time.time()
        names = list(plan.tensors)
        offs = w.add_parts("gguf", (plan.tensors[n].part() for n in names), TENSOR_ALIGN)
        job._report("gguf", w.entries[-1][2], time.time() - t)
        meta = {
            "format": "granite", "version": 2, "name": kv["general.name"], "arch": ARCH, "converter": {"tool": "tools/convert/convert.py"},
            "sources": sources, "gguf_kv": kv,
            "tensors": {n: {"type": TYPE_NAME[x.type_id], "type_id": x.type_id, "shape": x.shape, "bytes": x.bytes, "offset": off}
                        for (n, x), off in zip(plan.tensors.items(), offs)},
            "license": {"name": kv["general.license"]}, "hf_config": st.config,
            "checkpoint": {
                "config_sha256": file_sha256(st.dir / "config.json"), "expert_types": plan.expert_bits(),
                "weights": "the routed experts' GGUF blocks as stored; the Mamba-2 projections and the embedding BF16 as stored; the shared "
                           "expert, the attention and the output head rounded from BF16 to Q8_0; a projection is the two cards' shares, in "
                           "units of 32 rows in the tensor cores' operand order"},
        }
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
