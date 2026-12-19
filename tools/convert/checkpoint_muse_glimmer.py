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
the gain the model applies (1 + weight). The vision tower is not converted. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np

import checkpoint as C
import model_sections as S
from model_file import TENSOR_ALIGN, ModelWriter, Stream

ARCH = "muse_glimmer"
MODEL_TYPE = "muse_glimmer"
# pack tensor types: ggml's F32 and F16, and this model's three
F32, F16, FRAG_CODES, FRAG_SCALES, ROW_CODES = 0, 1, 1010, 1011, 1012
TYPE_NAME = {F32: "F32", F16: "F16", FRAG_CODES: "FQ4_FRAG", FRAG_SCALES: "FQ4_FRAG_SCALES", ROW_CODES: "FQ4_ROWS"}
GROUP = 256
CARDS = 2
LM = "model.language_model."
CHUNK = 64 << 20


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

    def __init__(self, ck: C.Checkpoint):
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

    def _name(self, module: str) -> str:
        return module if module == "lm_head" else LM + module

    def _need(self, module: str, rows: int, cols: int) -> None:
        self.ck.need(module + ".weight_packed", "U8", [rows, cols // 2])
        self.ck.need(module + ".weight_scale", "F16", [rows, cols // GROUP])
        self.ck.need(module + ".weight_offset", "F16", [rows, cols // GROUP])

    def _load(self, module: str):
        """A projection's codes [rows][K / 2], scales and offsets [rows][G]; the last few stay in memory."""
        if module not in self._src:
            while len(self._src) >= 8:
                self._src.pop(next(iter(self._src)))
            ck = self.ck
            shape = ck.t[module + ".weight_packed"][3]
            groups = ck.t[module + ".weight_scale"][3][1]
            self._src[module] = (ck.raw(module + ".weight_packed").reshape(shape),
                                 ck.raw(module + ".weight_scale").view("<u2").reshape(shape[0], groups),
                                 ck.raw(module + ".weight_offset").view("<u2").reshape(shape[0], groups))
        return self._src[module]

    def _stored(self, name: str, type_id: int, shape, src: str) -> None:
        path, off, _, _, n = self.ck.t[src]
        self.tensors[name] = Tensor(type_id, shape, n, lambda: (str(path), off, n))

    def _gain(self, name: str, src: str, add: float) -> None:
        def make():
            return (self.ck.values(src).astype(np.float32) + np.float32(add)).astype("<f4")
        self.tensors[name] = Tensor(F32, [self.E], self.E * 4, make)

    def _pair(self, name: str, rows: int, cols: int, codes, scales) -> None:
        self.tensors[name] = Tensor(FRAG_CODES, [cols, rows], rows * cols // 2, codes)
        self.tensors[name + ".s"] = Tensor(FRAG_SCALES, [cols // GROUP, rows], rows * (cols // GROUP) * 4, scales)

    def _rows(self, name: str, parts, cols: int) -> None:
        """The rows `parts` (module, first, count), one after another, of projections that read the same activation."""
        rows = sum(n for _, _, n in parts)

        def take(i):
            return np.concatenate([self._load(m)[i][a:a + n] for m, a, n in parts]) if len(parts) > 1 else \
                self._load(parts[0][0])[i][parts[0][1]:parts[0][1] + parts[0][2]]
        self._pair(name, rows, cols, lambda: frag_codes(take(0)), lambda: frag_scales(take(1), take(2)))

    def _cols(self, name: str, module: str, rows: int, first: int, count: int) -> None:
        """Columns first .. first + count of every row of a projection that writes the residual."""
        g0, g1 = first // GROUP, (first + count) // GROUP
        self._pair(name, rows, count,
                   lambda: frag_codes(self._load(module)[0][:, first // 2:(first + count) // 2]),
                   lambda: frag_scales(self._load(module)[1][:, g0:g1], self._load(module)[2][:, g0:g1]))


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
        plan = Plan(ck)
        name = a.name or "Muse Glimmer 1.5 30B INT4"
        kv = model_kv(ck, name)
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
            tens = {n: {"type": TYPE_NAME[plan.tensors[n].type_id], "type_id": plan.tensors[n].type_id,
                        "shape": plan.tensors[n].shape, "bytes": plan.tensors[n].bytes, "offset": off}
                    for n, off in zip(names, offs)}
            lic = kv.get("general.license", "")
            meta = {
                "format": "granite", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": lic},
                "hf_config": ck.config,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "quantization_spec": json.loads((ck.dir / "qat_quantization_spec.json").read_text(encoding="utf-8")),
                    "weights": "the release's 4-bit codes, fp16 scales and fractional offsets as stored; a projection "
                               "is the two cards' shares, codes in the tensor cores' operand order",
                    "norms": "FP32; a block norm as 1 + weight",
                    "vision": "not converted"},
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
