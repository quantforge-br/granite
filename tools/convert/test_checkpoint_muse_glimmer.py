"""Tests for checkpoint_muse_glimmer.py (convert.py --checkpoint DIR on a muse_glimmer checkpoint) on a tiny synthetic
checkpoint shaped as Meta's INT4 release: two layers (a sliding-window one, a full-attention one), every projection as
packed 4-bit codes with an fp16 scale and offset per 256 weights, BF16 norms, the quantization spec and tokenizer files.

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


def spec(group=256, kv_layers=(1,)):
    return {"qat_recipe_name": "INT4w / INT8a / Q4-global-KV",
            "weights": {"format": "fractional_q4", "bits": 4, "group_size": group},
            "activations": {"format": "int8", "granularity": "dynamic_per_token", "symmetry": "symmetric"},
            "kv_cache": {"format": "fractional_q4", "bits": 4, "group_size": 32, "layer_indices": list(kv_layers)}}


def config(rope=(500000.0, 0)):
    text = {"hidden_size": E, "intermediate_size": F, "vocab_size": V, "num_attention_heads": NH, "num_key_value_heads": NKV,
            "head_dim": HD, "num_hidden_layers": LAYERS, "hidden_activation": "silu", "attention_bias": False,
            "layer_types": TYPES, "layer_rope_theta": list(rope), "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "sliding_window": 64, "output_multiplier": 0.25, "final_logit_softcapping": 20.0, "eos_token_id": 17,
            "bos_token_id": 16}
    return {"model_type": "muse_glimmer", "text_config": text}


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
        names = list(self.tens)
        write_safetensors(d / "model-00001-of-00002.safetensors", {k: self.tens[k] for k in names[:len(names) // 2]})
        write_safetensors(d / "model-00002-of-00002.safetensors", {k: self.tens[k] for k in names[len(names) // 2:]})
        (d / "config.json").write_text(json.dumps(config()))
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


def convert(d: Path, out: Path):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(out), "--workers", "2"],
                          capture_output=True, text=True)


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

    def test_another_recipe_is_refused(self):
        for change in ("weights", "kv_layers", "rope"):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "ckpt"
                d.mkdir()
                for p in self.dir.iterdir():
                    (d / p.name).symlink_to(p) if p.suffix == ".safetensors" else (d / p.name).write_bytes(p.read_bytes())
                if change == "weights":
                    (d / "qat_quantization_spec.json").write_text(json.dumps(spec(group=128)))
                elif change == "kv_layers":
                    (d / "qat_quantization_spec.json").write_text(json.dumps(spec(kv_layers=(0,))))
                else:
                    (d / "config.json").write_text(json.dumps(config(rope=(500000.0, 500000.0))))
                r = convert(d, Path(tmp) / "out.granite")
                self.assertNotEqual(r.returncode, 0, change)
                self.assertFalse((Path(tmp) / "out.granite").exists(), change)


if __name__ == "__main__":
    unittest.main()
