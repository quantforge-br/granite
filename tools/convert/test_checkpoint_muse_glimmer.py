"""Tests for checkpoint_muse_glimmer.py (convert.py --checkpoint DIR on a muse_glimmer checkpoint) on a tiny synthetic
checkpoint shaped as Meta's INT4 release: two layers (a sliding-window one, a full-attention one), every projection as
packed 4-bit codes with an fp16 scale and offset per 256 weights, BF16 norms, the quantization spec and tokenizer files,
and a four-layer vision tower quantized as the release's (int4_affine and int8_symmetric per 32 weights);
and with --drafter on a tiny DFlash 2 assistant of two layers shaped as the release's.

    python3 tools/convert/test_checkpoint_muse_glimmer.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_muse_glimmer.py'"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_muse_glimmer as M  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

E, F, NH, NKV, HD, V, LAYERS = 256, 512, 4, 2, 128, 32, 2
QD = NH * HD
TYPES = ["sliding_attention", "full_attention"]
TOKENS = list("abcdefghijklmnop") + ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>",
                                     "<|patch|>"]
LM = "model.language_model."
PROJECTIONS = (("self_attn.q_proj", QD, E), ("self_attn.gate_proj", QD, E), ("self_attn.k_proj", NKV * HD, E),
               ("self_attn.v_proj", NKV * HD, E), ("self_attn.o_proj", E, QD), ("mlp.gate_proj", F, E),
               ("mlp.up_proj", F, E), ("mlp.down_proj", E, F))
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
VH, VFFN, VL, VHEADS, VP, PATCH, MERGE, SIDE = 64, 128, 4, 2, 96, 14, 2, 2
VT = "model.vision_tower."
INT4 = (("attn.q_proj", VH, VH), ("attn.k_proj", VH, VH), ("attn.proj", VH, VH), ("mlp.fc1", VFFN, VH))
INT8 = (("attn.v_proj", VH, VH), ("mlp.fc2", VH, VFFN))
VISION_TYPES = ["window_attention"] * 3 + ["full_attention"]


def spec(group=256, kv_layers=(1,)):
    return {"qat_recipe_name": "INT4w / INT8a / Q4-global-KV",
            "weights": {"format": "fractional_q4", "bits": 4, "group_size": group},
            "activations": {"format": "int8", "granularity": "dynamic_per_token", "symmetry": "symmetric"},
            "kv_cache": {"format": "fractional_q4", "bits": 4, "group_size": 32, "layer_indices": list(kv_layers)}}


def config(rope=(500000.0, 0), vision_types=VISION_TYPES):
    text = {"hidden_size": E, "intermediate_size": F, "vocab_size": V, "num_attention_heads": NH, "num_key_value_heads": NKV,
            "head_dim": HD, "num_hidden_layers": LAYERS, "hidden_activation": "silu", "attention_bias": False,
            "layer_types": TYPES, "layer_rope_theta": list(rope), "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "sliding_window": 64, "output_multiplier": 0.25, "final_logit_softcapping": 20.0, "eos_token_id": 17,
            "bos_token_id": 16}
    vision = {"model_type": "muse_glimmer_vision", "hidden_act": "gelu", "hidden_size": VH, "intermediate_size": VFFN,
              "layer_norm_eps": 1e-5, "layer_types": list(vision_types), "merge_size": MERGE, "num_attention_heads": VHEADS,
              "num_hidden_layers": VL, "patch_size": PATCH, "patch_temporal": 2, "pos_emb_height": SIDE,
              "pos_emb_width": SIDE, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
              "use_ij_pos_encoding": True, "video_compression_ratio": 4}
    return {"model_type": "muse_glimmer", "text_config": text, "vision_config": vision, "projector_hidden_act": "gelu",
            "projector_hidden_size": VP}


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bits, round to nearest even (torch's .to(torch.bfloat16) for finite values)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def release_int4(codes, scale, low):
    """packed_quant_config.json's int4_affine dequant before the bf16 rounding: q * scale + min, fp32."""
    rows, cols = codes.shape
    return (codes.astype(np.float32).reshape(rows, cols // 32, 32) * scale.astype(np.float32)[..., None]
            + low.astype(np.float32)[..., None]).reshape(rows, cols)


def release_int8(weight, scale):
    rows, cols = weight.shape
    return (weight.astype(np.float32).reshape(rows, cols // 32, 32) * scale.astype(np.float32)[..., None]).reshape(rows, cols)


def ggml_q4_1(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """ggml's dequantize_row_q4_1 over block_q4_1 {half d; half m; uint8 qs[16]}: y[j] = (qs[j] & 15) * d + m,
    y[j + 16] = (qs[j] >> 4) * d + m."""
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 32, 20)
    d = b[..., 0:2].copy().view("<f2")[..., 0].astype(np.float32)
    m = b[..., 2:4].copy().view("<f2")[..., 0].astype(np.float32)
    q = np.concatenate([b[..., 4:] & 15, b[..., 4:] >> 4], -1).astype(np.float32)
    return (q * d[..., None] + m[..., None]).reshape(rows, cols)


def ggml_q8_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """ggml's dequantize_row_q8_0 over block_q8_0 {half d; int8 qs[32]}: y[j] = qs[j] * d."""
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 32, 34)
    d = b[..., 0:2].copy().view("<f2")[..., 0].astype(np.float32)
    return (b[..., 2:].copy().view(np.int8).astype(np.float32) * d[..., None]).reshape(rows, cols)


def interleaved(x: np.ndarray, heads: int) -> np.ndarray:
    """llama.cpp's _unpermute_for_rope: rows of each head from half-split order (x0..x47, y0..y47) to pairs."""
    rows = x.shape[0]
    return x.reshape(heads, 2, rows // heads // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)


class Fixture:
    """The checkpoint's tensors as the test reads them back: a projection's codes [rows][K], scales and offsets."""

    def __init__(self, d: Path):
        self.rng = np.random.default_rng(11)
        self.codes, self.scale, self.offset, self.norm, self.tens = {}, {}, {}, {}, {}
        self.packed("lm_head", V, E)
        self.packed(LM + "embed_tokens", V, E)
        for l in range(LAYERS):
            p = f"{LM}layers.{l}."
            for name, rows, cols in PROJECTIONS:
                self.packed(p + name, rows, cols)
            for name in NORMS:
                self.bf16(p + name + ".weight")
        self.bf16(LM + "norm.weight")
        self.vision()
        names = list(self.tens)
        write_safetensors(d / "model-00001-of-00002.safetensors", {k: self.tens[k] for k in names[:len(names) // 2]})
        write_safetensors(d / "model-00002-of-00002.safetensors", {k: self.tens[k] for k in names[len(names) // 2:]})
        (d / "config.json").write_text(json.dumps(config()))
        (d / "processor_config.json").write_text(json.dumps({"image_processor": {
            "image_mean": [0.25, 0.5, 0.75], "image_std": [0.5, 0.125, 0.5], "merge_size": MERGE, "patch_size": PATCH}}))
        (d / "qat_quantization_spec.json").write_text(json.dumps(spec()))
        (d / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.95, "top_k": 64, "eos_token_id": [17, 19]}))
        (d / "README.md").write_text("---\nlicense: other\n---\n# card\n")
        (d / "chat_template.jinja").write_text("{{ messages }}")
        (d / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(TOKENS[:16])}, "merges": [["a", "b"], ["c", "d"]],
                      "ignore_merges": True},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": C.O200K_HF_SPLIT}}, {"type": "ByteLevel"}]},
            "added_tokens": [{"id": 16 + i, "content": t, "special": True} for i, t in enumerate(TOKENS[16:])]}))
        (d / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>"}))

    def packed(self, name, rows, cols):
        codes = self.rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        scale = self.rng.uniform(0.001, 0.02, size=(rows, cols // 256)).astype("<f2")
        offset = self.rng.uniform(-9.0, -6.0, size=(rows, cols // 256)).astype("<f2")
        self.codes[name], self.scale[name], self.offset[name] = codes, scale, offset
        self.tens[name + ".weight_packed"] = ("U8", (rows, cols // 2), (codes[:, 0::2] | (codes[:, 1::2] << 4)).tobytes())
        self.tens[name + ".weight_scale"] = ("F16", scale.shape, scale.tobytes())
        self.tens[name + ".weight_offset"] = ("F16", offset.shape, offset.tobytes())

    def bf16(self, name):
        x = (self.rng.integers(-64, 64, size=(E,)) / 64).astype(np.float32)
        self.norm[name] = x
        self.tens[name] = ("BF16", (E,), (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def vision(self):
        """The vision tower as the release stores it, with fp16 scales and minimums of every sign and size."""
        self.vq = {}
        for l in range(VL):
            p = f"{VT}layers.{l}."
            for name, rows, cols in INT4:
                codes = self.rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
                scale = self.rng.uniform(1e-4, 0.05, size=(rows, cols // 32)).astype("<f2")
                low = self.rng.uniform(-0.4, 0.1, size=(rows, cols // 32)).astype("<f2")
                self.vq[p + name] = (codes, scale, low)
                self.tens[p + name + ".weight_packed"] = ("U8", (rows, cols // 2), (codes[:, 0::2] | (codes[:, 1::2] << 4)).tobytes())
                self.tens[p + name + ".weight_scale"] = ("F16", scale.shape, scale.tobytes())
                self.tens[p + name + ".weight_min"] = ("F16", low.shape, low.tobytes())
                self.vbf16(p + name + ".bias", (rows,))
            for name, rows, cols in INT8:
                weight = self.rng.integers(-127, 128, size=(rows, cols), dtype=np.int8)
                scale = self.rng.uniform(1e-4, 0.01, size=(rows, cols // 32)).astype("<f2")
                self.vq[p + name] = (weight, scale)
                self.tens[p + name + ".weight"] = ("I8", (rows, cols), weight.tobytes())
                self.tens[p + name + ".weight_scale"] = ("F16", scale.shape, scale.tobytes())
                self.vbf16(p + name + ".bias", (rows,))
            for name in ("norm1", "norm2"):
                self.vbf16(p + name + ".weight", (VH,))
                self.vbf16(p + name + ".bias", (VH,))
        for name in ("ln_pre", "ln_post"):
            self.vbf16(VT + name + ".weight", (VH,))
            self.vbf16(VT + name + ".bias", (VH,))
        self.vbf16(VT + "patch_embedder.patch_embedding.weight", (VH, 2 * 3 * PATCH * PATCH))
        self.vbf16(VT + "patch_embedder.position_embedding_table.weight", (SIDE * SIDE, VH))
        self.vbf16("model.vision_adapter.fc1.weight", (VP, VH * MERGE * MERGE))
        self.vbf16("model.vision_adapter.fc2.weight", (VP, VP))
        self.vbf16("model.vision_projection.weight", (E, VP))

    def vbf16(self, name, shape):
        x = (self.rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        self.norm[name] = x
        self.tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())


def share_codes(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """A share's codes [rows][cols] out of the pack's order: for a tile of 16 rows and a step of 64 columns, lane
    4 g + t holds four words, the 8 codes from column 8 t of row g, of row g + 8, then both from column 32 + 8 t."""
    w = np.frombuffer(raw, "<u4").reshape(rows // 16, cols // 64, 32, 4)
    out = np.empty((rows, cols), np.uint8)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for word in range(4):
            r, c = g + 8 * (word & 1), 8 * t + 32 * (word >> 1)
            for i in range(8):
                out[r::16, c + i::64] = (w[:, :, lane, word] >> (4 * i)) & 15
    return out


def share_scales(raw: bytes, rows: int, groups: int):
    """A share's scales and offsets [rows][groups] out of the pack's order: for a tile and a group, row g's word then
    row g + 8's, the scale's bits below the offset's."""
    w = np.frombuffer(raw, "<u4").reshape(rows // 16, groups, 8, 2)
    scale, offset = np.empty((rows, groups), "<u2"), np.empty((rows, groups), "<u2")
    for g in range(8):
        for half in range(2):
            scale[g + 8 * half::16] = (w[:, :, g, half] & 0xFFFF).astype("<u2")
            offset[g + 8 * half::16] = (w[:, :, g, half] >> 16).astype("<u2")
    return scale.view("<f2"), offset.view("<f2")


def convert(d: Path, out: Path, drafter: Path | None = None):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(out), "--workers", "2"] +
                          (["--drafter", str(drafter)] if drafter else []), capture_output=True, text=True)


DL, DF, DH, DKV, GROUPS, RANK, TOP, MASK = 2, 768, 4, 2, 16, 32, 4, 22
DQ, DK = DH * HD, DKV * HD
DRAFT_PROJECTIONS = (("self_attn.q_proj", DQ, E), ("self_attn.k_proj", DK, E), ("self_attn.v_proj", DK, E),
                     ("self_attn.o_proj", E, DQ), ("mlp.gate_proj", DF, E), ("mlp.up_proj", DF, E), ("mlp.down_proj", E, DF))


def draft_config(**change):
    c = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": E, "intermediate_size": DF,
         "num_hidden_layers": DL, "num_attention_heads": DH, "num_key_value_heads": DKV, "head_dim": HD,
         "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "vocab_size": V,
         "hidden_act": "silu", "attention_bias": False, "is_causal": False, "sliding_window": 48,
         "layer_types": ["sliding_attention"] * DL,
         "dflash_config": {"block_size": 16, "mask_token_id": MASK, "target_layer_ids": [0, 1], "conv_kernel_size": 2,
                           "conv_group_size": E // GROUPS, "selector_rank": RANK, "selector_top_k": TOP},
         "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256, "format": "packed"}}
    c.update(change)
    return c


class DraftFixture(Fixture):
    """The drafter's tensors: its packed projections, and BF16 tensors of any shape kept as the bytes and the values."""

    def __init__(self, d: Path):
        self.rng = np.random.default_rng(13)
        self.codes, self.scale, self.offset, self.norm, self.tens, self.raw = {}, {}, {}, {}, {}, {}
        self.packed("fc", E, 2 * E)
        for l in range(DL):
            p = f"layers.{l}."
            for name, rows, cols in DRAFT_PROJECTIONS:
                self.packed(p + name, rows, cols)
            for name, shape in (("input_layernorm.weight", (E,)), ("post_attention_layernorm.weight", (E,)),
                                ("self_attn.q_norm.weight", (HD,)), ("self_attn.k_norm.weight", (HD,)),
                                ("attention_conv.kernel_projection.weight", (4 * GROUPS, E)),
                                ("attention_conv.base_kernel", (2, 2, E)), ("mlp_conv.kernel_projection.weight", (4 * GROUPS, E)),
                                ("mlp_conv.base_kernel", (2, 2, E))):
                self.values(p + name, shape)
        for name, shape in (("hidden_norm.weight", (E,)), ("norm.weight", (E,)),
                            ("candidate_selector.hidden_projection.weight", (RANK, E)),
                            ("candidate_selector.predecessor_codebook", (V, RANK)),
                            ("candidate_selector.successor_codebook", (V, RANK))):
            self.values(name, shape)
        write_safetensors(d / "model.safetensors", self.tens)
        (d / "config.json").write_text(json.dumps(draft_config()))

    def values(self, name, shape):
        x = (self.rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        self.norm[name] = x
        self.raw[name] = (x.view(np.uint32) >> 16).astype("<u2").tobytes()
        self.tens[name] = ("BF16", shape, self.raw[name])


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "ckpt"
        cls.dir.mkdir()
        cls.fx = Fixture(cls.dir)
        cls.out = Path(cls.tmp.name) / "tiny.granite"
        r = convert(cls.dir, cls.out)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.mf = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.mf.read("meta"))
        cls.gguf = cls.mf.read("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name):
        t = self.meta["tensors"][name]
        return t, self.gguf[t["offset"]:t["offset"] + t["bytes"]]

    def share(self, name, rows, cols):
        t, raw = self.tensor(name)
        s, sraw = self.tensor(name + ".s")
        self.assertEqual((t["type"], t["type_id"], t["shape"]), ("FQ4_FRAG", M.FRAG_CODES, [cols, rows]), name)
        self.assertEqual((s["type"], s["type_id"], s["shape"]), ("FQ4_FRAG_SCALES", M.FRAG_SCALES, [cols // 256, rows]), name)
        return (share_codes(raw, rows, cols),) + share_scales(sraw, rows, cols // 256)

    def test_the_metadata_names_the_model(self):
        kv = self.meta["gguf_kv"]
        self.assertEqual(self.meta["arch"], "muse_glimmer")
        self.assertEqual(kv["general.architecture"], "muse_glimmer")
        self.assertEqual(kv["muse_glimmer.block_count"], LAYERS)
        self.assertEqual(kv["muse_glimmer.attention.sliding_window_pattern"], [True, False])
        self.assertEqual(kv["muse_glimmer.attention.sliding_window"], 64)
        self.assertEqual(kv["muse_glimmer.eos_token_ids"], [17, 19])
        self.assertEqual((kv["muse_glimmer.quant.weight_group"], kv["muse_glimmer.quant.kv_group"]), (256, 32))
        self.assertEqual(kv["tokenizer.ggml.pre"], "muse_glimmer")
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), V)
        self.assertEqual(self.meta["checkpoint"]["quantization_spec"], spec())
        self.assertEqual([s["path"] for s in self.meta["sources"]], ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
        self.assertFalse([k for k in kv if ".dflash2." in k] + [n for n in self.meta["tensors"] if n.startswith("dflash2.")])

    def test_the_embedding_is_copied_as_stored(self):
        fx, name = self.fx, LM + "embed_tokens"
        t, raw = self.tensor("token_embd")
        self.assertEqual((t["type_id"], t["shape"]), (M.ROW_CODES, [E, V]))
        self.assertEqual(raw, fx.tens[name + ".weight_packed"][2])
        for part, src in (("scale", fx.scale), ("offset", fx.offset)):
            t, raw = self.tensor("token_embd." + part)
            self.assertEqual((t["type_id"], t["shape"]), (M.F16, [E // 256, V]))
            np.testing.assert_array_equal(np.frombuffer(raw, "<f2").reshape(V, E // 256), src[name])

    def test_a_share_that_reads_the_residual_is_the_cards_rows(self):
        fx, qh, hf = self.fx, QD // 2, F // 2
        for l in range(LAYERS):
            p = f"{LM}layers.{l}."
            for c in range(2):
                parts = {f"blk.{l}.attn_in.{c}": [("self_attn.q_proj", c * qh, qh), ("self_attn.gate_proj", c * qh, qh),
                                                   ("self_attn.k_proj", c * HD, HD), ("self_attn.v_proj", c * HD, HD)],
                         f"blk.{l}.ffn_in.{c}": [("mlp.gate_proj", c * hf, hf), ("mlp.up_proj", c * hf, hf)]}
                for name, rows in parts.items():
                    n = sum(count for _, _, count in rows)
                    codes, scale, offset = self.share(name, n, E)
                    for got, src in ((codes, fx.codes), (scale, fx.scale), (offset, fx.offset)):
                        np.testing.assert_array_equal(got, np.concatenate([src[p + m][a:a + count] for m, a, count in rows]), name)
        for c in range(2):
            codes, scale, offset = self.share(f"output.{c}", V // 2, E)
            np.testing.assert_array_equal(codes, fx.codes["lm_head"][c * V // 2:(c + 1) * V // 2])
            np.testing.assert_array_equal(scale, fx.scale["lm_head"][c * V // 2:(c + 1) * V // 2])
            np.testing.assert_array_equal(offset, fx.offset["lm_head"][c * V // 2:(c + 1) * V // 2])

    def test_a_share_that_writes_the_residual_is_the_cards_columns(self):
        fx, qh, hf = self.fx, QD // 2, F // 2
        for l in range(LAYERS):
            p = f"{LM}layers.{l}."
            for c in range(2):
                for name, src, half in ((f"blk.{l}.attn_out.{c}", p + "self_attn.o_proj", qh), (f"blk.{l}.ffn_out.{c}", p + "mlp.down_proj", hf)):
                    codes, scale, offset = self.share(name, E, half)
                    np.testing.assert_array_equal(codes, fx.codes[src][:, c * half:(c + 1) * half], name)
                    g0, g1 = c * half // 256, (c + 1) * half // 256
                    np.testing.assert_array_equal(scale, fx.scale[src][:, g0:g1], name)
                    np.testing.assert_array_equal(offset, fx.offset[src][:, g0:g1], name)

    def test_a_block_norm_is_the_gain_the_model_applies(self):
        fx = self.fx
        for l in range(LAYERS):
            for name, src in zip(("attn_norm", "attn_post_norm", "ffn_norm", "ffn_post_norm"), NORMS):
                t, raw = self.tensor(f"blk.{l}.{name}")
                self.assertEqual((t["type"], t["shape"]), ("F32", [E]))
                np.testing.assert_array_equal(np.frombuffer(raw, "<f4"), fx.norm[f"{LM}layers.{l}.{src}.weight"] + np.float32(1.0))
        t, raw = self.tensor("output_norm")
        np.testing.assert_array_equal(np.frombuffer(raw, "<f4"), fx.norm[LM + "norm.weight"])

    def test_a_share_is_whole_tensor_core_operands(self):
        # the order the kernel's first operand takes: checked against the codes' own bytes, which need no reordering
        packed = np.arange(16 * 32, dtype=np.uint8).reshape(16, 32)
        w = M.frag_codes(packed).reshape(1, 1, 32, 4)
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            for word, (row, col) in enumerate(((g, 8 * t), (g + 8, 8 * t), (g, 32 + 8 * t), (g + 8, 32 + 8 * t))):
                self.assertEqual(int(w[0, 0, lane, word]), int(packed[row, col // 2:col // 2 + 4].view("<u4")[0]))

    def vision(self):
        """The pack's vision/mmproj section parsed, its tensors by name, and a tensor's bytes."""
        cls = type(self)
        if "_vision" not in cls.__dict__:
            p = Path(cls.tmp.name) / "mmproj.gguf"
            p.write_bytes(cls.mf.read("vision/mmproj"))
            g = GGUFFile(p)
            cls._vision = (g, {t.name: t for t in g.tensors}, p.read_bytes())
        return cls._vision

    def vtensor(self, name, type_name, shape):
        g, ts, data = self.vision()
        t = ts[name]
        self.assertEqual((t.type_name, t.shape), (type_name, shape), name)
        return data[g.data_start + t.offset:g.data_start + t.offset + t.expected_bytes()]

    def test_a_q4_1_or_q8_0_block_is_the_release_formula_bit_for_bit(self):
        # scales and minimums over every finite fp16 (subnormals, both signs, the largest), codes at both ends: q * d
        # is exact in fp32 (15 and 19 significant bits), so ggml's dequant and the release's agree before the rounding
        rng = np.random.default_rng(5)
        rows, cols = 16, 256
        codes = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        codes[0], codes[1] = 0, 15
        scale = rng.integers(0, 0x7C00, size=(rows, cols // 32), dtype=np.uint16).view("<f2")
        low = (rng.integers(0, 0x7C00, size=(rows, cols // 32), dtype=np.uint16) |
               (rng.integers(0, 2, size=(rows, cols // 32), dtype=np.uint16) << 15)).view("<f2")
        got = ggml_q4_1(M.q4_1(codes[:, 0::2] | (codes[:, 1::2] << 4), scale, low).tobytes(), rows, cols)
        want = release_int4(codes, scale, low)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(bf16_bits(got), bf16_bits(want))
        weight = rng.integers(-127, 128, size=(rows, cols), dtype=np.int8)
        weight[0], weight[1] = -127, 127
        got = ggml_q8_0(M.q8_0(weight, scale).tobytes(), rows, cols)
        want = release_int8(weight, scale)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(bf16_bits(got), bf16_bits(want))

    def test_the_vision_section_is_llama_cpps_clip_gguf(self):
        g, ts, _ = self.vision()
        kv = g.metadata
        self.assertEqual((kv["general.architecture"], kv["general.type"], kv["clip.vision.projector_type"]),
                         ("clip", "mmproj", "muse-glimmer-1.5"))
        self.assertTrue(kv["clip.has_vision_encoder"])
        self.assertEqual([kv["clip.vision." + k] for k in ("projection_dim", "image_size", "patch_size", "embedding_length",
                                                            "feed_forward_length", "block_count", "attention.head_count",
                                                            "spatial_merge_size")],
                         [E, SIDE * PATCH * MERGE, PATCH, VH, VFFN, VL, VHEADS, MERGE])
        self.assertEqual((kv["clip.vision.image_mean"], kv["clip.vision.image_std"]), ([0.25, 0.5, 0.75], [0.5, 0.125, 0.5]))
        self.assertAlmostEqual(kv["clip.vision.attention.layer_norm_epsilon"], 1e-5)
        want = {"v.patch_embd.weight", "v.patch_embd.weight.1", "v.position_embd.weight", "v.pre_ln.weight", "v.pre_ln.bias",
                "v.post_ln.weight", "v.post_ln.bias", "mm.0.weight", "mm.1.weight", "mm.2.weight"}
        for l in range(VL):
            for t in ("ln1", "ln2", "attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"):
                want |= {f"v.blk.{l}.{t}.weight", f"v.blk.{l}.{t}.bias"}
        self.assertEqual(set(ts), want)
        self.assertEqual(self.meta["vision"]["projector"], "muse-glimmer-1.5")

    def test_the_vision_tensors_keep_the_release_bits(self):
        fx = self.fx

        def f32(name, src, shape):
            np.testing.assert_array_equal(np.frombuffer(self.vtensor(name, "F32", shape), "<f4").reshape(src.shape), src, name)

        for l in range(VL):
            p, b = f"{VT}layers.{l}.", f"v.blk.{l}."
            for (name, rows, cols), g in zip(INT4, ("attn_q", "attn_k", "attn_out", "ffn_up")):
                want, bias = release_int4(*fx.vq[p + name]), fx.norm[p + name + ".bias"]
                if g in ("attn_q", "attn_k"):
                    want, bias = interleaved(want, VHEADS), interleaved(bias, VHEADS)
                got = ggml_q4_1(self.vtensor(b + g + ".weight", "Q4_1", [cols, rows]), rows, cols)
                np.testing.assert_array_equal(bf16_bits(got), bf16_bits(want), b + g)
                f32(b + g + ".bias", bias, [rows])
            for (name, rows, cols), g in zip(INT8, ("attn_v", "ffn_down")):
                got = ggml_q8_0(self.vtensor(b + g + ".weight", "Q8_0", [cols, rows]), rows, cols)
                np.testing.assert_array_equal(bf16_bits(got), bf16_bits(release_int8(*fx.vq[p + name])), b + g)
                f32(b + g + ".bias", fx.norm[p + name + ".bias"], [rows])
            for g, src in (("ln1", "norm1"), ("ln2", "norm2")):
                for s in ("weight", "bias"):
                    f32(f"{b}{g}.{s}", fx.norm[f"{p}{src}.{s}"], [VH])
        for g, src in (("pre_ln", "ln_pre"), ("post_ln", "ln_post")):
            for s in ("weight", "bias"):
                f32(f"v.{g}.{s}", fx.norm[f"{VT}{src}.{s}"], [VH])
        pe = fx.norm[VT + "patch_embedder.patch_embedding.weight"].reshape(VH, 2, 3, PATCH, PATCH)
        f32("v.patch_embd.weight", pe[:, 0], [PATCH, PATCH, 3, VH])
        f32("v.patch_embd.weight.1", pe[:, 1], [PATCH, PATCH, 3, VH])
        f32("v.position_embd.weight", fx.norm[VT + "patch_embedder.position_embedding_table.weight"], [VH, SIDE * SIDE])
        for i, (src, rows, cols) in enumerate((("model.vision_adapter.fc1.weight", VP, VH * MERGE * MERGE),
                                               ("model.vision_adapter.fc2.weight", VP, VP),
                                               ("model.vision_projection.weight", E, VP))):
            self.assertEqual(self.vtensor(f"mm.{i}.weight", "BF16", [cols, rows]), fx.tens[src][2])

    def test_another_recipe_is_refused(self):
        for change in ("weights", "kv_layers", "rope", "vision"):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "ckpt"
                d.mkdir()
                for p in self.dir.iterdir():
                    (d / p.name).symlink_to(p) if p.suffix == ".safetensors" else (d / p.name).write_bytes(p.read_bytes())
                if change == "weights":
                    (d / "qat_quantization_spec.json").write_text(json.dumps(spec(group=128)))
                elif change == "kv_layers":
                    (d / "qat_quantization_spec.json").write_text(json.dumps(spec(kv_layers=(0,))))
                elif change == "rope":
                    (d / "config.json").write_text(json.dumps(config(rope=(500000.0, 500000.0))))
                else:
                    (d / "config.json").write_text(json.dumps(config(vision_types=["window_attention"] * VL)))
                r = convert(d, Path(tmp) / "out.granite")
                self.assertNotEqual(r.returncode, 0, change)
                self.assertFalse((Path(tmp) / "out.granite").exists(), change)


class DrafterTest(ConvertTest):
    """The same checkpoint with --drafter: the model's tensors as before (the inherited tests), then the drafter's."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "ckpt"
        cls.draft_dir = Path(cls.tmp.name) / "assistant"
        cls.dir.mkdir()
        cls.draft_dir.mkdir()
        cls.fx = Fixture(cls.dir)
        cls.dx = DraftFixture(cls.draft_dir)
        cls.out = Path(cls.tmp.name) / "tiny.granite"
        r = convert(cls.dir, cls.out, cls.draft_dir)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.mf = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.mf.read("meta"))
        cls.gguf = cls.mf.read("gguf")

    def test_the_metadata_names_the_model(self):
        kv, A = self.meta["gguf_kv"], "muse_glimmer.dflash2."
        self.assertEqual(kv["muse_glimmer.block_count"], LAYERS)
        want = {"block_count": DL, "block_size": 16, "feed_forward_length": DF, "attention.head_count": DH,
                "attention.head_count_kv": DKV, "attention.key_length": HD, "attention.sliding_window": 48,
                "rope.freq_base": 500000.0, "mask_token_id": MASK, "target_layers": [0, 1], "conv_group_size": E // GROUPS,
                "selector.rank": RANK, "selector.top_k": TOP}
        self.assertEqual({k: kv[A + k] for k in want}, want)
        self.assertAlmostEqual(kv[A + "attention.layer_norm_rms_epsilon"], 1e-5)
        self.assertEqual([s["path"] for s in self.meta["sources"]][-1], "model.safetensors")
        self.assertEqual(self.meta["drafter"]["hf_config"], draft_config())

    def test_the_drafters_projections_are_whole(self):
        dx = self.dx
        for k in range(2):   # the feature projection: the columns that read target layer k
            codes, scale, offset = self.share(f"dflash2.fc.{k}", E, E)
            np.testing.assert_array_equal(codes, dx.codes["fc"][:, k * E:(k + 1) * E])
            np.testing.assert_array_equal(scale, dx.scale["fc"][:, k * E // 256:(k + 1) * E // 256])
            np.testing.assert_array_equal(offset, dx.offset["fc"][:, k * E // 256:(k + 1) * E // 256])
        for l in range(DL):
            p, b = f"layers.{l}.", f"dflash2.blk.{l}."
            for name, srcs, rows, cols in ((b + "q", ["self_attn.q_proj"], DQ, E), (b + "k", ["self_attn.k_proj"], DK, E),
                                           (b + "v", ["self_attn.v_proj"], DK, E), (b + "o", ["self_attn.o_proj"], E, DQ),
                                           (b + "ffn_in", ["mlp.gate_proj", "mlp.up_proj"], 2 * DF, E),
                                           (b + "ffn_out", ["mlp.down_proj"], E, DF)):
                codes, scale, offset = self.share(name, rows, cols)
                for got, src in ((codes, dx.codes), (scale, dx.scale), (offset, dx.offset)):
                    np.testing.assert_array_equal(got, np.concatenate([src[p + m] for m in srcs]), name)

    def test_the_drafters_other_tensors(self):
        dx = self.dx
        stored = {"dflash2.selector": ("candidate_selector.hidden_projection.weight", [E, RANK]),
                  "dflash2.selector.pred": ("candidate_selector.predecessor_codebook", [RANK, V]),
                  "dflash2.selector.succ": ("candidate_selector.successor_codebook", [RANK, V])}
        fp32 = {"dflash2.hidden_norm": ("hidden_norm.weight", [E]), "dflash2.output_norm": ("norm.weight", [E])}
        for l in range(DL):
            p, b = f"layers.{l}.", f"dflash2.blk.{l}."
            for conv, src in (("attn_conv", "attention_conv"), ("ffn_conv", "mlp_conv")):
                stored[b + conv] = (p + src + ".kernel_projection.weight", [E, 4 * GROUPS])
                fp32[b + conv + ".base"] = (p + src + ".base_kernel", [E, 2, 2])
            for name, src, n in (("attn_norm", "input_layernorm", E), ("ffn_norm", "post_attention_layernorm", E),
                                 ("q_norm", "self_attn.q_norm", HD), ("k_norm", "self_attn.k_norm", HD)):
                fp32[b + name] = (p + src + ".weight", [n])
        for name, (src, shape) in stored.items():
            t, raw = self.tensor(name)
            self.assertEqual((t["type"], t["type_id"], t["shape"]), ("BF16", M.BF16, shape), name)
            self.assertEqual(raw, dx.raw[src], name)
        for name, (src, shape) in fp32.items():
            t, raw = self.tensor(name)
            self.assertEqual((t["type"], t["shape"]), ("F32", shape), name)
            np.testing.assert_array_equal(np.frombuffer(raw, "<f4"), dx.norm[src].reshape(-1), name)

    def test_another_drafter_is_refused(self):
        changes = ({"is_causal": True}, {"hidden_size": 2 * E}, {"layer_types": ["full_attention"] * DL},
                   {"dflash_config": dict(draft_config()["dflash_config"], target_layer_ids=[1, 5])},
                   {"dflash_config": dict(draft_config()["dflash_config"], block_size=32)},
                   {"quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 128}})
        for change in changes:
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "assistant"
                d.mkdir()
                (d / "model.safetensors").symlink_to(self.draft_dir / "model.safetensors")
                (d / "config.json").write_text(json.dumps(draft_config(**change)))
                r = convert(self.dir, Path(tmp) / "out.granite", d)
                self.assertNotEqual(r.returncode, 0, str(change))
                self.assertFalse((Path(tmp) / "out.granite").exists(), str(change))


if __name__ == "__main__":
    unittest.main()
