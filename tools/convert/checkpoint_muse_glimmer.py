"""Meta's Muse Glimmer 1.5 INT4 release -> the muse_glimmer .granite pack (tools/convert/convert.py --checkpoint).

The release trains its text model with 4-bit weights: a code 0..15 per weight, and an fp16 scale and fractional offset
per 256 weights of a row (w = (code + offset) * scale). The pack keeps every code, scale and offset bit for bit and
only changes their order, so the engine reads them without a copy:

  * a projection is written as the two cards' shares of tensor parallelism. A card's share of a projection that
    reads the residual is half its rows (the card's query heads with their gates, its key and value head, its half
    of the MLP's hidden rows, its half of the vocabulary); of a projection that writes the residual, half its
    columns (the same heads, the same hidden rows). Projections that read the same activation are one matrix:
    `attn_in` holds a card's q, gate, k and v rows, `ffn_in` its gate and up rows.
  * a share's codes are in the order the 4-bit tensor cores take a 16-row operand (FRAG_CODES below), its scales and
    offsets beside them as one word per group and row (FRAG_SCALES).

The token embedding is copied as stored: a row is looked up, never multiplied. The norms are FP32, the block norms as
the gain the model applies (1 + weight). Needs numpy.

The vision tower, its adapter and the model's `vision_projection` go to the `vision/mmproj` section as llama.cpp's
clip GGUF (projector muse-glimmer-1.5: the tensor names, shapes and keys of its converter). The release's 4-bit
affine projections (q, k, out, fc1) are ggml's Q4_1 with the same bits (d the scale, m the minimum), its 8-bit ones
(v, fc2) Q8_0; q and k rows go from Hugging Face's half-split order to the interleaved one. The adapter and projection
stay BF16 as stored; vectors, the position table and the two temporal slabs of the patch embedding become F32 (exact).

--drafter DIR adds the release's DFlash 2 assistant (its own repository: config.json and one model.safetensors) to the
same pack as `dflash2.*`: its 4-bit projections whole, in the same operand order (the feature projection as one share
per target layer it reads); its kernel projections, the selector's projection and the selector's two codebooks BF16 as
stored; its norms and base kernels FP32.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np

import checkpoint as C
import model_sections as S
from gguf_writer import GGUFWriter
from model_file import TENSOR_ALIGN, ModelWriter, Stream

ARCH = "muse_glimmer"
MODEL_TYPE = "muse_glimmer"
# pack tensor types: ggml's F32 and F16, and this model's three
F32, F16, BF16, FRAG_CODES, FRAG_SCALES, ROW_CODES = 0, 1, 30, 1010, 1011, 1012
TYPE_NAME = {F32: "F32", F16: "F16", BF16: "BF16", FRAG_CODES: "FQ4_FRAG", FRAG_SCALES: "FQ4_FRAG_SCALES",
             ROW_CODES: "FQ4_ROWS"}
DRAFT = "dflash2."
MAX_BLOCK, MAX_TOP, MAX_TARGETS = 16, 20, 8     # what the engine's drafter runs
GROUP = 256
CARDS = 2
LM = "model.language_model."
CHUNK = 64 << 20
VT = "model.vision_tower."
PROJECTOR = "muse-glimmer-1.5"
VGROUP = 32                                     # the vision tower's quantization group: one Q4_1 / Q8_0 block
MOSTLY_Q4_1 = 3                                 # llama.cpp's file type of a GGUF most of whose matrices are Q4_1


def frag_codes(packed: np.ndarray) -> np.ndarray:
    """[rows][K / 2] code bytes (column 2i the low nibble of byte i) -> [rows / 16][K / 64][32][4] words: for a tile of
    16 rows and a step of 64 columns, lane l = 4 g + t holds the 8 codes from column 8 t of row g, of row g + 8, then
    the same two rows from column 32 + 8 t (mma m16n8k64's first operand, a code 4 bits of a word, column order)."""
    rows, kb = packed.shape
    if rows % 16 or kb % 32:
        raise S.ConvertError(f"a projection of {rows} rows and {2 * kb} columns is not whole 16 x 64 tiles")
    w = np.ascontiguousarray(packed).view("<u4").reshape(rows // 16, 2, 8, kb // 32, 2, 4)
    return np.ascontiguousarray(w.transpose(0, 3, 2, 5, 4, 1))


def frag_scales(scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """[rows][G] fp16 scales and offsets -> [rows / 16][G][8][2] words: for a tile and a group of 256 columns, row g's
    word then row g + 8's, a word the scale's bits below the offset's."""
    rows, groups = scale.shape
    s = scale.view("<u2").astype(np.uint32) | (offset.view("<u2").astype(np.uint32) << 16)
    return np.ascontiguousarray(s.reshape(rows // 16, 2, 8, groups).transpose(0, 3, 2, 1))


class Tensor:
    """One pack tensor: its type, its shape in GGUF order (innermost first), its size and what yields its bytes."""

    def __init__(self, type_id: int, shape, nbytes: int, make):
        self.type_id, self.shape, self.bytes, self.make = type_id, [int(d) for d in shape], int(nbytes), make

    def part(self):
        made = self.make()
        if isinstance(made, tuple):
            return made                                   # (path, offset, size): copied as stored
        data = made.tobytes() if isinstance(made, np.ndarray) else bytes(made)
        if len(data) != self.bytes:
            raise S.ConvertError(f"a tensor of {len(data)} bytes, expected {self.bytes}")
        return Stream(self.bytes, (data[i:i + CHUNK] for i in range(0, self.bytes, CHUNK)))


class Plan:
    """The pack's tensors in the order they are written. A projection's source is read once for both cards' shares."""

    def __init__(self, ck: C.Checkpoint, drafter: C.Checkpoint | None = None):
        self.ck = ck
        tc = ck.text
        self.E, self.F, self.V = int(tc["hidden_size"]), int(tc["intermediate_size"]), int(tc["vocab_size"])
        self.H, self.HK, self.D = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
        self.L = int(tc["num_hidden_layers"])
        E, F, V, H, HK, D = self.E, self.F, self.V, self.H, self.HK, self.D
        if E % GROUP or F % (2 * GROUP) or (H * D) % (2 * GROUP) or V % 32 or H % 2 or HK != CARDS or (H * D // 2) % 16 or D % 16:
            raise S.ConvertError("config.json: widths, heads or vocabulary that do not split over two cards in whole tiles")
        if tc.get("hidden_activation") != "silu" or tc.get("attention_bias"):
            raise S.ConvertError("config.json: a text model other than the SwiGLU one without attention biases")
        self.tensors: dict[str, Tensor] = {}
        self._src: dict[str, tuple] = {}
        for name, rows, cols in (("embed_tokens", V, E), ("lm_head", V, E)):
            self._need(self._name(name), rows, cols)
        for l in range(self.L):
            p = f"layers.{l}."
            for name, rows, cols in (("self_attn.q_proj", H * D, E), ("self_attn.gate_proj", H * D, E),
                                     ("self_attn.k_proj", HK * D, E), ("self_attn.v_proj", HK * D, E),
                                     ("self_attn.o_proj", E, H * D), ("mlp.gate_proj", F, E), ("mlp.up_proj", F, E),
                                     ("mlp.down_proj", E, F)):
                self._need(LM + p + name, rows, cols)
            for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                ck.need(LM + p + name + ".weight", "BF16", [E])
        ck.need(LM + "norm.weight", "BF16", [E])

        emb = self._name("embed_tokens")
        self._stored("token_embd", ROW_CODES, [E, V], emb + ".weight_packed")
        self._stored("token_embd.scale", F16, [E // GROUP, V], emb + ".weight_scale")
        self._stored("token_embd.offset", F16, [E // GROUP, V], emb + ".weight_offset")
        qh, hf = H * D // 2, F // 2
        for l in range(self.L):
            p, b = LM + f"layers.{l}.", f"blk.{l}."
            for g, src in (("attn_norm", "input_layernorm"), ("attn_post_norm", "post_attention_layernorm"),
                           ("ffn_norm", "pre_feedforward_layernorm"), ("ffn_post_norm", "post_feedforward_layernorm")):
                self._gain(b + g, p + src + ".weight", 1.0)
            for c in range(CARDS):
                self._rows(b + f"attn_in.{c}", [(p + "self_attn.q_proj", c * qh, qh), (p + "self_attn.gate_proj", c * qh, qh),
                                                (p + "self_attn.k_proj", c * D, D), (p + "self_attn.v_proj", c * D, D)], E)
                self._cols(b + f"attn_out.{c}", p + "self_attn.o_proj", E, c * qh, qh)
                self._rows(b + f"ffn_in.{c}", [(p + "mlp.gate_proj", c * hf, hf), (p + "mlp.up_proj", c * hf, hf)], E)
                self._cols(b + f"ffn_out.{c}", p + "mlp.down_proj", E, c * hf, hf)
        self._gain("output_norm", LM + "norm.weight", 0.0)
        for c in range(CARDS):
            self._rows(f"output.{c}", [("lm_head", c * V // 2, V // 2)], E)
        self.drafter_kv = self._drafter(drafter) if drafter is not None else {}

    def _drafter(self, dk: C.Checkpoint) -> dict:
        """The drafter's tensors after the model's, and its settings as the engine reads them."""
        kv = drafter_kv(dk, self.ck.text)
        A = ARCH + "." + DRAFT
        E, V = self.E, self.V
        L, F = kv[A + "block_count"], kv[A + "feed_forward_length"]
        Q = kv[A + "attention.head_count"] * kv[A + "attention.key_length"]
        KV = kv[A + "attention.head_count_kv"] * kv[A + "attention.key_length"]
        slots, rank = len(kv[A + "target_layers"]), kv[A + "selector.rank"]
        G4 = 4 * (E // kv[A + "conv_group_size"])
        self._need("fc", E, slots * E, dk)
        for l in range(L):
            p = f"layers.{l}."
            for name, rows, cols in (("self_attn.q_proj", Q, E), ("self_attn.k_proj", KV, E), ("self_attn.v_proj", KV, E),
                                     ("self_attn.o_proj", E, Q), ("mlp.gate_proj", F, E), ("mlp.up_proj", F, E),
                                     ("mlp.down_proj", E, F)):
                self._need(p + name, rows, cols, dk)
            for conv in ("attention_conv", "mlp_conv"):
                dk.need(p + conv + ".kernel_projection.weight", "BF16", [G4, E])
                dk.need(p + conv + ".base_kernel", "BF16", [2, 2, E])
        dk.need("candidate_selector.hidden_projection.weight", "BF16", [rank, E])
        for book in ("predecessor_codebook", "successor_codebook"):
            dk.need("candidate_selector." + book, "BF16", [V, rank])

        for k in range(slots):
            self._cols(DRAFT + f"fc.{k}", "fc", E, k * E, E, dk)
        for l in range(L):
            p, b = f"layers.{l}.", DRAFT + f"blk.{l}."
            self._rows(b + "q", [(p + "self_attn.q_proj", 0, Q)], E, dk)
            self._rows(b + "k", [(p + "self_attn.k_proj", 0, KV)], E, dk)
            self._rows(b + "v", [(p + "self_attn.v_proj", 0, KV)], E, dk)
            self._cols(b + "o", p + "self_attn.o_proj", E, 0, Q, dk)
            self._rows(b + "ffn_in", [(p + "mlp.gate_proj", 0, F), (p + "mlp.up_proj", 0, F)], E, dk)
            self._cols(b + "ffn_out", p + "mlp.down_proj", E, 0, F, dk)
            for g, src, n in (("attn_norm", "input_layernorm", E), ("ffn_norm", "post_attention_layernorm", E),
                              ("q_norm", "self_attn.q_norm", kv[A + "attention.key_length"]),
                              ("k_norm", "self_attn.k_norm", kv[A + "attention.key_length"])):
                self._f32(b + g, p + src + ".weight", [n], dk)
            for conv, src in (("attn_conv", "attention_conv"), ("ffn_conv", "mlp_conv")):
                self._stored(b + conv, BF16, [E, G4], p + src + ".kernel_projection.weight", dk)
                self._f32(b + conv + ".base", p + src + ".base_kernel", [2, 2, E], dk)
        self._f32(DRAFT + "hidden_norm", "hidden_norm.weight", [E], dk)
        self._f32(DRAFT + "output_norm", "norm.weight", [E], dk)
        self._stored(DRAFT + "selector", BF16, [E, rank], "candidate_selector.hidden_projection.weight", dk)
        self._stored(DRAFT + "selector.pred", BF16, [rank, V], "candidate_selector.predecessor_codebook", dk)
        self._stored(DRAFT + "selector.succ", BF16, [rank, V], "candidate_selector.successor_codebook", dk)
        return kv

    def _name(self, module: str) -> str:
        return module if module == "lm_head" else LM + module

    def _need(self, module: str, rows: int, cols: int, ck: C.Checkpoint | None = None) -> None:
        ck = ck or self.ck
        ck.need(module + ".weight_packed", "U8", [rows, cols // 2])
        ck.need(module + ".weight_scale", "F16", [rows, cols // GROUP])
        ck.need(module + ".weight_offset", "F16", [rows, cols // GROUP])

    def _load(self, module: str, ck: C.Checkpoint | None = None):
        """A projection's codes [rows][K / 2], scales and offsets [rows][G]; the last few stay in memory."""
        ck = ck or self.ck
        key = (id(ck), module)
        if key not in self._src:
            while len(self._src) >= 8:
                self._src.pop(next(iter(self._src)))
            shape = ck.t[module + ".weight_packed"][3]
            groups = ck.t[module + ".weight_scale"][3][1]
            self._src[key] = (ck.raw(module + ".weight_packed").reshape(shape),
                              ck.raw(module + ".weight_scale").view("<u2").reshape(shape[0], groups),
                              ck.raw(module + ".weight_offset").view("<u2").reshape(shape[0], groups))
        return self._src[key]

    def _stored(self, name: str, type_id: int, shape, src: str, ck: C.Checkpoint | None = None) -> None:
        path, off, _, _, n = (ck or self.ck).t[src]
        self.tensors[name] = Tensor(type_id, shape, n, lambda: (str(path), off, n))

    def _gain(self, name: str, src: str, add: float) -> None:
        def make():
            return (self.ck.values(src).astype(np.float32) + np.float32(add)).astype("<f4")
        self.tensors[name] = Tensor(F32, [self.E], self.E * 4, make)

    def _f32(self, name: str, src: str, shape, ck: C.Checkpoint) -> None:
        """A BF16 tensor of `shape` (outermost first) as FP32."""
        ck.need(src, "BF16", list(shape))
        self.tensors[name] = Tensor(F32, list(reversed(shape)), int(np.prod(shape)) * 4,
                                    lambda: ck.values(src).astype("<f4"))

    def _pair(self, name: str, rows: int, cols: int, codes, scales) -> None:
        self.tensors[name] = Tensor(FRAG_CODES, [cols, rows], rows * cols // 2, codes)
        self.tensors[name + ".s"] = Tensor(FRAG_SCALES, [cols // GROUP, rows], rows * (cols // GROUP) * 4, scales)

    def _rows(self, name: str, parts, cols: int, ck: C.Checkpoint | None = None) -> None:
        """The rows `parts` (module, first, count), one after another, of projections that read the same activation."""
        rows = sum(n for _, _, n in parts)

        def take(i):
            return np.concatenate([self._load(m, ck)[i][a:a + n] for m, a, n in parts]) if len(parts) > 1 else \
                self._load(parts[0][0], ck)[i][parts[0][1]:parts[0][1] + parts[0][2]]
        self._pair(name, rows, cols, lambda: frag_codes(take(0)), lambda: frag_scales(take(1), take(2)))

    def _cols(self, name: str, module: str, rows: int, first: int, count: int, ck: C.Checkpoint | None = None) -> None:
        """Columns first .. first + count of every row of a projection that writes the residual."""
        g0, g1 = first // GROUP, (first + count) // GROUP
        self._pair(name, rows, count,
                   lambda: frag_codes(self._load(module, ck)[0][:, first // 2:(first + count) // 2]),
                   lambda: frag_scales(self._load(module, ck)[1][:, g0:g1], self._load(module, ck)[2][:, g0:g1]))


def drafter_kv(dk: C.Checkpoint, tc: dict) -> dict:
    """A DFlash 2 drafter's settings for the model `tc`; raises when the engine does not run it."""
    c, A = dk.config, ARCH + "." + DRAFT
    d = c.get("dflash_config")
    if not isinstance(d, dict):
        raise S.ConvertError(f"{dk.dir}/config.json: no dflash_config, not a DFlash 2 drafter")
    try:
        E, F, L = int(c["hidden_size"]), int(c["intermediate_size"]), int(c["num_hidden_layers"])
        H, HK, D = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
        block, group, taps = int(d["block_size"]), int(d["conv_group_size"]), int(d["conv_kernel_size"])
        rank, top, mask = int(d["selector_rank"]), int(d["selector_top_k"]), int(d["mask_token_id"])
        targets = [int(t) for t in d["target_layer_ids"]]
        window, theta = int(c["sliding_window"]), float(c["rope_parameters"]["rope_theta"])
        q = c["quantization_config"]
    except (KeyError, TypeError, ValueError) as e:
        raise S.ConvertError(f"{dk.dir}/config.json: a drafter setting is missing or malformed ({e})") from None
    if E != int(tc["hidden_size"]) or int(c["vocab_size"]) != int(tc["vocab_size"]):
        raise S.ConvertError("the drafter's width or vocabulary is not the model's")
    if D != 128 or H < 1 or HK < 1 or H % HK or (H * D) % GROUP or (HK * D) % 64 or F % GROUP or L < 1 or L > 15:
        raise S.ConvertError("the drafter's heads or widths are not whole tiles and groups")
    if c.get("is_causal") is not False or c.get("layer_types") != ["sliding_attention"] * L or window < 1:
        raise S.ConvertError("a drafter other than the one of sliding-window layers whose block is not causal")
    if c.get("hidden_act") != "silu" or c.get("attention_bias") or c["rope_parameters"].get("rope_type") != "default":
        raise S.ConvertError("a drafter other than the SwiGLU one with default rotary positions and no attention biases")
    if (q.get("quant_method"), q.get("bits"), q.get("group_size")) != ("fractional_q4", 4, GROUP):
        raise S.ConvertError("a drafter whose weights are not the release's 4-bit ones")
    if not 2 <= block <= MAX_BLOCK or taps != 2 or group < 1 or E % group or not 1 <= top <= MAX_TOP or rank < 1:
        raise S.ConvertError(f"a drafter block the engine does not run (2 to {MAX_BLOCK} rows, two-tap convolutions, at "
                             f"most {MAX_TOP} candidates a row)")
    if not targets or len(targets) > MAX_TARGETS or targets != sorted(set(targets)) or targets[0] < 0 or \
            targets[-1] >= int(tc["num_hidden_layers"]):
        raise S.ConvertError("the drafter's target layers are not layers of the model, in order")
    if not 0 <= mask < int(tc["vocab_size"]):
        raise S.ConvertError("the drafter's mask token is not in the vocabulary")
    if d.get("sample_from_anchor") or c.get("sample_from_anchor") or float(d.get("input_embedding_scale", 1.0)) != 1.0 or \
            float(d.get("output_multiplier", 1.0)) != 1.0 or d.get("final_logit_softcapping"):
        raise S.ConvertError("a drafter whose anchor predicts, or with scaled embeddings or capped logits")
    return {A + "block_count": L, A + "block_size": block, A + "feed_forward_length": F,
            A + "attention.head_count": H, A + "attention.head_count_kv": HK, A + "attention.key_length": D,
            A + "attention.sliding_window": window, A + "attention.layer_norm_rms_epsilon": C.f32(c["rms_norm_eps"]),
            A + "rope.freq_base": C.f32(theta), A + "mask_token_id": mask, A + "target_layers": targets,
            A + "conv_group_size": group, A + "selector.rank": rank, A + "selector.top_k": top}


def model_kv(ck: C.Checkpoint, name: str) -> dict:
    tc = ck.text
    d = ck.dir
    A = ARCH + "."
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    spec = d / "qat_quantization_spec.json"
    if not spec.is_file():
        raise S.ConvertError(f"{spec} not found: not the INT4 release")
    q = json.loads(spec.read_text(encoding="utf-8"))
    n_layers = int(tc["num_hidden_layers"])
    if len(tc["layer_types"]) != n_layers or set(tc["layer_types"]) - {"full_attention", "sliding_attention"}:
        raise S.ConvertError("config.json: layer types other than full_attention and sliding_attention")
    full = [l for l, t in enumerate(tc["layer_types"]) if t == "full_attention"]
    if any(bool(tc["layer_rope_theta"][l]) == (l in full) for l in range(n_layers)):
        raise S.ConvertError("config.json: a full-attention layer with rotary positions, or a sliding one without")
    theta = {float(t) for t in tc["layer_rope_theta"] if t}
    if theta != {float(tc["rope_parameters"]["rope_theta"])} or tc["rope_parameters"].get("rope_type") != "default":
        raise S.ConvertError("config.json: rotary positions other than the default ones of one base")
    w, a, kvq = q["weights"], q["activations"], q["kv_cache"]
    if (w["format"], w["bits"], w["group_size"]) != ("fractional_q4", 4, GROUP) or \
            (a["format"], a["granularity"], a["symmetry"]) != ("int8", "dynamic_per_token", "symmetric") or \
            (kvq["format"], kvq["bits"], kvq["group_size"]) != ("fractional_q4", 4, 32) or \
            [int(x) for x in kvq["layer_indices"]] != full:
        raise S.ConvertError("qat_quantization_spec.json: a recipe other than INT4w / INT8a / Q4-global-KV")
    kv: dict = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if "license" in card:
        kv["general.license"] = card["license"]
    eos = gen.get("eos_token_id", tc["eos_token_id"])
    kv.update({
        A + "block_count": n_layers,
        A + "context_length": int(tc["max_position_embeddings"]),
        A + "embedding_length": int(tc["hidden_size"]),
        A + "feed_forward_length": int(tc["intermediate_size"]),
        A + "vocab_size": int(tc["vocab_size"]),
        A + "attention.head_count": int(tc["num_attention_heads"]),
        A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
        A + "attention.key_length": int(tc["head_dim"]),
        A + "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"]),
        A + "attention.post_norm_epsilon": C.f32(tc["post_norm_eps"]),
        A + "attention.qk_scale": C.f32(tc["qk_scale_factor"]),
        A + "attention.sliding_window": int(tc["sliding_window"]),
        A + "attention.sliding_window_pattern": [l not in full for l in range(n_layers)],
        A + "rope.freq_base": C.f32(tc["rope_parameters"]["rope_theta"]),
        A + "output_multiplier": C.f32(tc["output_multiplier"]),
        A + "final_logit_softcapping": C.f32(tc["final_logit_softcapping"]),
        A + "eos_token_ids": [int(x) for x in (eos if isinstance(eos, list) else [eos])],
        A + "quant.recipe": q["qat_recipe_name"],
        A + "quant.weight_group": GROUP,
        A + "quant.kv_group": int(kvq["group_size"]),
        "general.quantization_version": 2,
    })
    kv.update(C.tokenizer_kv(ck, ARCH, C.O200K_HF_SPLIT))
    return kv


def q4_1(packed: np.ndarray, scale: np.ndarray, low: np.ndarray) -> np.ndarray:
    """int4_affine rows ([rows][K / 2] codes, column 2i the low nibble of byte i; fp16 scale and minimum per 32 columns)
    -> ggml Q4_1 blocks [rows][K / 32][20]: d, m, then byte j holds column j low and column j + 16 high."""
    rows, groups = scale.shape
    codes = np.stack([packed & 15, packed >> 4], -1).reshape(rows, groups, 2, 16)
    out = np.empty((rows, groups, 20), np.uint8)
    out[..., 0:2] = scale.view(np.uint8).reshape(rows, groups, 2)
    out[..., 2:4] = low.view(np.uint8).reshape(rows, groups, 2)
    out[..., 4:] = codes[:, :, 0] | (codes[:, :, 1] << 4)
    return out


def q8_0(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """int8_symmetric rows ([rows][K] int8, fp16 scale per 32 columns) -> ggml Q8_0 blocks [rows][K / 32][34]."""
    rows, groups = scale.shape
    out = np.empty((rows, groups, 34), np.uint8)
    out[..., 0:2] = scale.view(np.uint8).reshape(rows, groups, 2)
    out[..., 2:] = weight.view(np.uint8).reshape(rows, groups, VGROUP)
    return out


def interleave(rows: int, heads: int) -> np.ndarray:
    """Row i of the interleaved order is this row of Hugging Face's half-split one (llama.cpp's _unpermute_for_rope)."""
    return np.arange(rows).reshape(heads, 2, rows // heads // 2).transpose(0, 2, 1).reshape(-1)


class Vision:
    """The release's vision tower, adapter and projection, checked against the encoder llama.cpp's muse-glimmer-1.5
    projector runs; write() makes its clip GGUF."""

    def __init__(self, ck: C.Checkpoint):
        c, vc = ck.config, ck.config.get("vision_config")
        self.ck = ck
        if not isinstance(vc, dict) or vc.get("model_type") != "muse_glimmer_vision":
            raise S.ConvertError("config.json: no muse_glimmer_vision tower")
        try:
            h, ffn, L = int(vc["hidden_size"]), int(vc["intermediate_size"]), int(vc["num_hidden_layers"])
            heads, patch, merge = int(vc["num_attention_heads"]), int(vc["patch_size"]), int(vc["merge_size"])
            ph, pw, pt = int(vc["pos_emb_height"]), int(vc["pos_emb_width"]), int(vc["patch_temporal"])
            P, out = int(c["projector_hidden_size"]), int(ck.text["hidden_size"])
            theta = float(vc["rope_parameters"]["rope_theta"])
        except (KeyError, TypeError, ValueError) as e:
            raise S.ConvertError(f"config.json: a vision setting is missing or malformed ({e})") from None
        sparse = ["full_attention" if l == L - 1 or (l + 1) % 4 == 0 else "window_attention" for l in range(L)]
        if not vc.get("use_ij_pos_encoding") or int(vc.get("video_compression_ratio", 0)) != 4 or pt != 2:
            raise S.ConvertError("config.json: a vision tower other than Muse Glimmer 1.5's (ij positions, video "
                                 "compression 4, two temporal slabs)")
        if vc.get("layer_types") != sparse or ph != pw or theta != 10000.0 or \
                vc["rope_parameters"].get("rope_type") != "default" or h % heads or (h // heads) % 4:
            raise S.ConvertError("config.json: a vision tower whose window layers, position table or rotary positions "
                                 "are not the ones of llama.cpp's muse-glimmer-1.5 encoder")
        if vc.get("hidden_act") != "gelu" or c.get("projector_hidden_act") != "gelu":
            raise S.ConvertError("config.json: a vision tower or adapter whose activation is not GELU")
        if h % VGROUP or ffn % VGROUP:
            raise S.ConvertError("config.json: vision widths that are not whole 32-column groups")
        self.h, self.ffn, self.L, self.heads, self.patch, self.merge, self.side = h, ffn, L, heads, patch, merge, ph
        self.P, self.out, self.eps = P, out, C.f32(vc["layer_norm_eps"])
        pp = json.loads((ck.dir / "processor_config.json").read_text(encoding="utf-8")).get("image_processor", {}) \
            if (ck.dir / "processor_config.json").is_file() else {}
        if "image_mean" not in pp or "image_std" not in pp:
            raise S.ConvertError("processor_config.json: no image_processor image_mean / image_std")
        self.mean, self.std = [float(x) for x in pp["image_mean"]], [float(x) for x in pp["image_std"]]
        self.used: set[str] = set()
        self._need(VT + "patch_embedder.patch_embedding.weight", "BF16", [h, pt * 3 * patch * patch])
        self._need(VT + "patch_embedder.position_embedding_table.weight", "BF16", [ph * pw, h])
        for n in ("ln_pre", "ln_post"):
            for s in ("weight", "bias"):
                self._need(f"{VT}{n}.{s}", "BF16", [h])
        for l in range(L):
            p = f"{VT}layers.{l}."
            for n in ("norm1", "norm2"):
                for s in ("weight", "bias"):
                    self._need(f"{p}{n}.{s}", "BF16", [h])
            for n, rows, cols in (("attn.q_proj", h, h), ("attn.k_proj", h, h), ("attn.proj", h, h), ("mlp.fc1", ffn, h)):
                self._need(p + n + ".weight_packed", "U8", [rows, cols // 2])
                self._need(p + n + ".weight_scale", "F16", [rows, cols // VGROUP])
                self._need(p + n + ".weight_min", "F16", [rows, cols // VGROUP])
                self._need(p + n + ".bias", "BF16", [rows])
            for n, rows, cols in (("attn.v_proj", h, h), ("mlp.fc2", h, ffn)):
                self._need(p + n + ".weight", "I8", [rows, cols])
                self._need(p + n + ".weight_scale", "F16", [rows, cols // VGROUP])
                self._need(p + n + ".bias", "BF16", [rows])
        self._need("model.vision_adapter.fc1.weight", "BF16", [P, h * merge * merge])
        self._need("model.vision_adapter.fc2.weight", "BF16", [P, P])
        self._need("model.vision_projection.weight", "BF16", [out, P])
        left = sorted(k for k in ck.t if k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."))
                      and k not in self.used)
        if left:
            raise S.ConvertError(f"vision tensors llama.cpp's muse-glimmer-1.5 encoder has no place for: {', '.join(left[:4])}")

    def _need(self, name: str, dtype: str, shape) -> None:
        self.ck.need(name, dtype, shape)
        self.used.add(name)

    def kv(self, name: str, license: str = "") -> list:
        """The GGUF's keys as (key, value, type), those of llama.cpp's converter."""
        return [("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
                ("general.name", name + " (mmproj)", "string")] + \
            ([("general.license", license, "string")] if license else []) + \
            [("general.file_type", MOSTLY_Q4_1, "u32"), ("clip.has_vision_encoder", True, "bool"),
             ("clip.vision.projection_dim", self.out, "u32"),
             ("clip.vision.image_size", self.side * self.patch * self.merge, "u32"),
             ("clip.vision.patch_size", self.patch, "u32"), ("clip.vision.embedding_length", self.h, "u32"),
             ("clip.vision.feed_forward_length", self.ffn, "u32"), ("clip.vision.block_count", self.L, "u32"),
             ("clip.vision.attention.head_count", self.heads, "u32"),
             ("clip.vision.image_mean", self.mean, "array:f32"), ("clip.vision.image_std", self.std, "array:f32"),
             ("clip.vision.projector_type", PROJECTOR, "string"),
             ("clip.vision.attention.layer_norm_epsilon", self.eps, "f32"),
             ("clip.vision.spatial_merge_size", self.merge, "u32"), ("general.quantization_version", 2, "u32")]

    def write(self, out: pathlib.Path, name: str, license: str = "") -> None:
        ck, h, patch = self.ck, self.h, self.patch
        w = GGUFWriter()
        for k, v, t in self.kv(name, license):
            w.add(k, v, t)

        def f32(gname, src, perm=None):
            x = ck.values(src)
            w.add_raw(gname, list(reversed(x.shape)), "F32", np.ascontiguousarray(x if perm is None else x[perm], "<f4").tobytes())

        def raw(src, dtype, shape):
            return ck.raw(src).view(dtype).reshape(shape)

        pe = ck.values(VT + "patch_embedder.patch_embedding.weight").reshape(h, 2, 3, patch, patch)
        for t, suffix in ((0, ""), (1, ".1")):
            w.add_raw("v.patch_embd.weight" + suffix, [patch, patch, 3, h], "F32", np.ascontiguousarray(pe[:, t], "<f4").tobytes())
        f32("v.position_embd.weight", VT + "patch_embedder.position_embedding_table.weight")
        f32("v.pre_ln.weight", VT + "ln_pre.weight")
        f32("v.pre_ln.bias", VT + "ln_pre.bias")
        rope = interleave(h, self.heads)
        for l in range(self.L):
            p, b = f"{VT}layers.{l}.", f"v.blk.{l}."
            for g, src in (("ln1", "norm1"), ("ln2", "norm2")):
                f32(b + g + ".weight", p + src + ".weight")
                f32(b + g + ".bias", p + src + ".bias")
            for g, src, rows, cols in (("attn_q", "attn.q_proj", h, h), ("attn_k", "attn.k_proj", h, h),
                                       ("attn_out", "attn.proj", h, h), ("ffn_up", "mlp.fc1", self.ffn, h)):
                perm = rope if g in ("attn_q", "attn_k") else slice(None)
                blocks = q4_1(raw(p + src + ".weight_packed", np.uint8, [rows, cols // 2])[perm],
                              raw(p + src + ".weight_scale", "<u2", [rows, cols // VGROUP])[perm],
                              raw(p + src + ".weight_min", "<u2", [rows, cols // VGROUP])[perm])
                w.add_raw(b + g + ".weight", [cols, rows], "Q4_1", blocks.tobytes())
                f32(b + g + ".bias", p + src + ".bias", perm)
            for g, src, rows, cols in (("attn_v", "attn.v_proj", h, h), ("ffn_down", "mlp.fc2", h, self.ffn)):
                blocks = q8_0(raw(p + src + ".weight", np.int8, [rows, cols]), raw(p + src + ".weight_scale", "<u2", [rows, cols // VGROUP]))
                w.add_raw(b + g + ".weight", [cols, rows], "Q8_0", blocks.tobytes())
                f32(b + g + ".bias", p + src + ".bias")
        f32("v.post_ln.weight", VT + "ln_post.weight")
        f32("v.post_ln.bias", VT + "ln_post.bias")
        for i, src in enumerate(("model.vision_adapter.fc1.weight", "model.vision_adapter.fc2.weight", "model.vision_projection.weight")):
            rows, cols = ck.t[src][3]
            w.add_raw(f"mm.{i}.weight", [cols, rows], "BF16", ck.raw(src).tobytes())
        w.write(out)


def build(a, Job, fingerprint, die) -> None:
    import os
    import tempfile
    import tokenizer
    out = pathlib.Path(a.out)
    partial = pathlib.Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = C.Checkpoint(a.checkpoint)
        dk = C.Checkpoint(a.drafter, single=True) if a.drafter else None
        plan = Plan(ck, dk)
        vision = Vision(ck)
        name = a.name or "Muse Glimmer 1.5 30B INT4"
        kv = model_kv(ck, name)
        kv.update(plan.drafter_kv)
    except S.ConvertError as e:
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
            mp = pathlib.Path(tmp) / "mmproj.gguf"
            vision.write(mp, name, kv.get("general.license", ""))
            job.file("vision/mmproj", mp)
            tens = {n: {"type": TYPE_NAME[plan.tensors[n].type_id], "type_id": plan.tensors[n].type_id,
                        "shape": plan.tensors[n].shape, "bytes": plan.tensors[n].bytes, "offset": off}
                    for n, off in zip(names, offs)}
            lic = kv.get("general.license", "")
            meta = {
                "format": "granite", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                            for p in ck.shards + (dk.shards if dk else [])],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": lic},
                "hf_config": ck.config,
                "vision": {"projector": PROJECTOR,
                           "source": "the release's vision tower, adapter and vision_projection: int4_affine as Q4_1, "
                                     "int8_symmetric as Q8_0 (the same bits), BF16 matrices as stored, vectors and "
                                     "embeddings F32"},
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "quantization_spec": json.loads((ck.dir / "qat_quantization_spec.json").read_text(encoding="utf-8")),
                    "weights": "the release's 4-bit codes, fp16 scales and fractional offsets as stored; a projection "
                               "is the two cards' shares, codes in the tensor cores' operand order",
                    "norms": "FP32; a block norm as 1 + weight"},
            }
            if dk:
                meta["drafter"] = {
                    "dir": pathlib.Path(a.drafter).name,
                    "config_sha256": hashlib.sha256((dk.dir / "config.json").read_bytes()).hexdigest(),
                    "hf_config": dk.config,
                    "weights": "the assistant's 4-bit codes, fp16 scales and fractional offsets as stored, a projection "
                               "whole in the tensor cores' operand order; BF16 tensors as stored or as FP32"}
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
