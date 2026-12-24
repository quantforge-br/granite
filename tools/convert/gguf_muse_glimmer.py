"""A GGUF of Muse Glimmer 1.5 with a type a tensor (ISTA-DASLab's GSQ-RCO files) -> the muse_glimmer .granite pack
(tools/convert/convert.py --checkpoint RELEASE --gguf FILE).

The weights are the GGUF's, block for block: a projection is split into the two cards' shares of tensor parallelism,
each in the order the products' lanes read a block (iq_frag.py), under its own name since a layer's projections differ
in type (attn_q, attn_gate, attn_k, attn_v, attn_out, ffn_gate, ffn_up, ffn_down, each `.0` and `.1`). GGUF interleaves
the rotary pairs of the query and key rows; the pack takes them back to the release's order, which moves whole rows.
The embedding is copied as stored (BF16) and the norms are the file's (FP32, the block norms with their 1 already
added). The settings, the tokenizer and the chat template come from the release, whose geometry and vocabulary the file
has to match, and so does the DFlash 2 drafter (--drafter). An importance matrix of the model (--imatrix, llama.cpp's
GGUF of it) names the columns of each input that a prompt's products take apart from the int8 ones: `blk.L.attn_in.apart`
and `blk.L.ffn_in.apart`, and `blk.L.attn_out.apart.0` and `.1` of each card's half. Needs numpy.
"""
from __future__ import annotations

import pathlib
import struct

import numpy as np

import checkpoint as C
import checkpoint_muse_glimmer as M
import iq_frag as F
import model_sections as S
from gguf_reader import GGUFFile

WIDE = 256
APART = 64   # kIqApart, granite/models/muse_glimmer/kernels.hpp


def columns_apart(in_sum2: np.ndarray) -> np.ndarray:
    """The APART columns of an input to take apart, ascending, by their mean squares: each time the largest of the group
    of 256 whose two largest are the farthest apart, the column that costs the ones beside it the most of their step."""
    left, taken = in_sum2.astype(np.float64).reshape(-1, WIDE).copy(), []
    for _ in range(APART):
        top = np.partition(left, -2, axis=1)[:, -2:]
        g = int(np.argmax(top[:, 1] - top[:, 0]))
        c = int(np.argmax(left[g]))
        taken.append(g * WIDE + c)
        left[g, c] = 0
    return np.sort(np.array(taken, "<i4"))


def rope_rows(raw: np.ndarray, heads: int, dim: int) -> np.ndarray:
    """[heads * dim][...] rows with a head's rotary pairs side by side -> the first of every pair, then the second."""
    x = raw.reshape((heads, dim // 2, 2) + raw.shape[1:])
    return np.ascontiguousarray(np.swapaxes(x, 1, 2)).reshape(raw.shape)


def read_gguf(path: pathlib.Path) -> GGUFFile:
    try:
        return GGUFFile(path)
    except (ValueError, KeyError, struct.error) as e:
        raise S.ConvertError(f"{path}: {e}") from None


class GgufPlan(M.Plan):
    """The pack's tensors, the projections read from the GGUF and the drafter from its checkpoint."""

    def __init__(self, ck: C.Checkpoint, path: pathlib.Path, drafter: C.Checkpoint | None = None,
                 imatrix: pathlib.Path | None = None):
        self.geometry(ck)
        self.size = path.stat().st_size
        self.gguf = read_gguf(path)
        self.info = {t.name: t for t in self.gguf.tensors}
        if len(self.info) != len(self.gguf.tensors):
            raise S.ConvertError(f"{path}: two tensors of one name")
        self._check(ck.text)
        E, Fw, V, H, HK, D = self.E, self.F, self.V, self.H, self.HK, self.D
        self._copy("token_embd", "token_embd.weight", M.BF16, [E, V])
        qh, hf = H * D // 2, Fw // 2
        for l in range(self.L):
            b = f"blk.{l}."
            for to, src in (("attn_norm", "attn_norm"), ("attn_post_norm", "post_attention_norm"), ("ffn_norm", "ffn_norm"),
                            ("ffn_post_norm", "post_ffw_norm")):
                self._copy(b + to, b + src + ".weight", M.F32, [E])
            for c in range(M.CARDS):
                self._share(b + f"attn_q.{c}", b + "attn_q", H * D, E, (c * qh, qh), heads=H)
                self._share(b + f"attn_gate.{c}", b + "attn_gate", H * D, E, (c * qh, qh))
                self._share(b + f"attn_k.{c}", b + "attn_k", HK * D, E, (c * D, D), heads=HK)
                self._share(b + f"attn_v.{c}", b + "attn_v", HK * D, E, (c * D, D))
                self._share(b + f"attn_out.{c}", b + "attn_output", E, H * D, part=(c * qh, qh))
                self._share(b + f"ffn_gate.{c}", b + "ffn_gate", Fw, E, (c * hf, hf), signed=True)
                self._share(b + f"ffn_up.{c}", b + "ffn_up", Fw, E, (c * hf, hf), signed=True)
                self._share(b + f"ffn_down.{c}", b + "ffn_down", E, Fw, part=(c * hf, hf))
            if not np.all(self._f32s(b + "attn_k_norm.weight", D) == 1) or \
                    not np.all(self._f32s(b + "attn_q_norm.weight", D) == C.f32(ck.text["qk_scale_factor"])):
                raise S.ConvertError(f"{b}attn_q_norm / attn_k_norm: other than the release's constant scale")
        self._copy("output_norm", "output_norm.weight", M.F32, [E])
        for c in range(M.CARDS):
            self._share(f"output.{c}", "output", V, E, (c * V // 2, V // 2))
        self.matrix = read_gguf(imatrix) if imatrix else None
        if self.matrix:
            self._apart()
        self.drafter_kv = self._drafter(drafter) if drafter is not None else {}

    def name(self) -> str | None:
        """The file's name for the model, with the type its file name ends in: general.name leaves a mix's type out."""
        name, label = self.gguf.metadata.get("general.name"), self.gguf.path.stem.rpartition("-")[2]
        typed = "-" in self.gguf.path.stem and any(c.isdigit() for c in label)
        return f"{name}-{label}" if name and typed and not name.endswith(label) else name

    def kv(self) -> dict:
        """The settings that differ from the INT4 release's: its recipe is not this file's."""
        A = M.ARCH + "."
        apart = {A + "quant.columns_apart": APART} if self.matrix else {}
        return {A + "quant.recipe": str(self.gguf.metadata.get("general.name", self.gguf.path.stem)),
                A + "quant.weight_format": "gguf", A + "quant.weight_group": WIDE, A + "quant.kv_group": 32,
                A + "quant.kv_bits": 8} | apart

    def _apart(self) -> None:
        """The columns apart of the inputs whose products take them so: not the MLP's second, which has none that stand out
        the same in every token."""
        path, size, qh = self.matrix.path, self.matrix.path.stat().st_size, self.H * self.D // 2
        info = {t.name: t for t in self.matrix.tensors}

        def add(to: str, src: str, whole: int, at: int, n: int) -> None:
            t = info.get(src + ".weight.in_sum2")
            if t is None or t.type_id != M.F32 or t.expected_bytes() != 4 * whole or \
                    self.matrix.data_start + t.offset + 4 * whole > size:
                raise S.ConvertError(f"{path}: no mean squares of {src}'s {whole} inputs")
            sums = np.fromfile(path, "<f4", whole, offset=self.matrix.data_start + t.offset)[at:at + n]
            if not np.all(np.isfinite(sums)) or np.any(sums < 0) or np.count_nonzero(sums) < APART:
                raise S.ConvertError(f"{path}: {src}: values that are not mean squares")
            self.tensors[to] = M.Tensor(M.I32, [APART], 4 * APART, lambda: columns_apart(sums))
        for l in range(self.L):
            b = f"blk.{l}."
            add(b + "attn_in.apart", b + "attn_q", self.E, 0, self.E)
            add(b + "ffn_in.apart", b + "ffn_gate", self.E, 0, self.E)
            for c in range(M.CARDS):
                add(b + f"attn_out.apart.{c}", b + "attn_output", 2 * qh, c * qh, qh)

    def _check(self, tc: dict) -> None:
        m, A = self.gguf.metadata, "muse-glimmer."
        if m.get("general.architecture") != "muse-glimmer":
            raise S.ConvertError(f"{self.gguf.path}: architecture {m.get('general.architecture')!r}, not muse-glimmer")
        want = {"block_count": self.L, "embedding_length": self.E, "feed_forward_length": self.F, "attention.head_count": self.H,
                "attention.head_count_kv": self.HK, "attention.key_length": self.D, "attention.sliding_window": int(tc["sliding_window"]),
                "attention.sliding_window_pattern": [t == "sliding_attention" for t in tc["layer_types"]],
                "rope.freq_base": C.f32(tc["rope_parameters"]["rope_theta"]), "logit_scale": C.f32(tc["output_multiplier"]),
                "final_logit_softcapping": C.f32(tc["final_logit_softcapping"]),
                "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"])}
        for k, v in want.items():
            if m.get(A + k) != v:
                raise S.ConvertError(f"{self.gguf.path}: {A + k} is {m.get(A + k)!r}, the checkpoint's {v!r}")

    def check_tokens(self, tokens) -> None:
        theirs = self.gguf.metadata.get("tokenizer.ggml.tokens")
        if theirs != list(tokens):
            raise S.ConvertError(f"{self.gguf.path}: a vocabulary other than the checkpoint's")

    def _raw(self, name: str) -> np.ndarray:
        t = self.info[name]
        return np.memmap(self.gguf.path, np.uint8, "r", self.gguf.data_start + t.offset, t.expected_bytes())

    def _need_gguf(self, name: str, shape, types) -> int:
        t = self.info.get(name)
        if t is None:
            raise S.ConvertError(f"{self.gguf.path}: no tensor {name}")
        if t.shape != list(shape) or t.type_id not in types or t.expected_bytes() is None:
            raise S.ConvertError(f"{self.gguf.path}: {name} is {t.type_name} {t.shape}, which the engine has no layout for")
        if self.gguf.data_start + t.offset + t.expected_bytes() > self.size:
            raise S.ConvertError(f"{self.gguf.path}: {name} ends past the file, which is not whole")
        return t.type_id

    def _f32s(self, name: str, n: int) -> np.ndarray:
        self._need_gguf(name, [n], (M.F32,))
        return self._raw(name).view("<f4")

    def _copy(self, to: str, name: str, type_id: int, shape) -> None:
        self._need_gguf(name, shape, (type_id,))
        t = self.info[name]
        at, n = self.gguf.data_start + t.offset, t.expected_bytes()
        self.tensors[to] = M.Tensor(type_id, shape, n, lambda: (str(self.gguf.path), at, n))

    def _share(self, to: str, name: str, rows: int, cols: int, take=None, part=None, heads: int = 0, signed: bool = False) -> None:
        """Rows take = (first, count) of a projection, or columns part = (first, count) of all its rows. `signed`: in the
        signed order of the type (iq_frag.SIGNED), if it has one: the MLP's first projection, which has the rows to pay for
        the table's 32 KiB of a block's shared memory."""
        name += ".weight"
        ty = self._need_gguf(name, [cols, rows], F.BYTES)
        n_rows, n_cols = (rows, part[1]) if part else (take[1], cols)
        size, order = F.BYTES[ty], F.SIGNED.get(ty, ty) if signed else ty

        def make():
            b = self._raw(name).reshape(rows, cols // WIDE, size)
            if heads:
                b = rope_rows(b, heads, rows // heads)
            b = b[:, part[0] // WIDE:(part[0] + part[1]) // WIDE] if part else b[take[0]:take[0] + take[1]]
            return F.pack(order, np.ascontiguousarray(b))
        self.tensors[to] = M.Tensor(M.GGUF_FRAG + order, [n_cols, n_rows], n_rows * (n_cols // WIDE) * F.PACKED[order], make)
