"""Tests for nemotron_h_dflash2.py on a tiny drafter.

    python3 -m unittest discover -s tools/convert -p 'test_nemotron_h_dflash2.py'"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import nemotron_h_dflash2 as N  # noqa: E402
import units32 as U  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402

E, F, V, H, D, R, G = 128, 128, 64, 4, 32, 32, 16
CONFIG = {
    "architectures": ["DFlash2DraftModel"], "num_hidden_layers": 2, "hidden_size": E, "intermediate_size": F, "num_attention_heads": H,
    "num_key_value_heads": 2, "head_dim": D, "hidden_act": "silu", "rms_norm_eps": 1e-6, "attention_bias": False, "rope_theta": 10000000,
    "sliding_window": 96, "layer_types": ["sliding_attention", "full_attention"], "vocab_size": V, "is_causal": False,
    "dflash_config": {"target_layer_ids": [1, 3], "block_size": 8, "mask_token_id": 9, "conv_group_size": G, "conv_kernel_size": 2,
                      "selector_rank": R, "selector_top_k": 16, "causal": False}}


def tensors() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    shapes = {"fc.weight": (E, 2 * E), "hidden_norm.weight": (E,), "norm.weight": (E,), "candidate_selector.hidden_projection.weight": (R, E),
              "candidate_selector.predecessor_codebook": (V, R), "candidate_selector.successor_codebook": (V, R)}
    for l in range(2):
        p = f"layers.{l}."
        shapes |= {p + "input_layernorm.weight": (E,), p + "post_attention_layernorm.weight": (E,), p + "self_attn.q_norm.weight": (D,),
                   p + "self_attn.k_norm.weight": (D,), p + "self_attn.q_proj.weight": (H * D, E), p + "self_attn.k_proj.weight": (2 * D, E),
                   p + "self_attn.v_proj.weight": (2 * D, E), p + "self_attn.o_proj.weight": (E, H * D), p + "mlp.gate_proj.weight": (F, E),
                   p + "mlp.up_proj.weight": (F, E), p + "mlp.down_proj.weight": (E, F)}
        for half in ("attention_conv", "mlp_conv"):
            shapes |= {f"{p}{half}.base_kernel": (2, 2, E), f"{p}{half}.kernel_projection.weight": (4 * E // G, E)}
    return {k: (rng.standard_normal(s, np.float32).view(np.uint32) >> 16).astype("<u2") for k, s in shapes.items()}


def write(at: Path, config: dict, x: dict) -> Path:
    at.mkdir()
    (at / "config.json").write_text(json.dumps(config))
    header, offset = {}, 0
    for k, v in x.items():
        header[k] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [offset, offset + v.nbytes]}
        offset += v.nbytes
    raw = json.dumps(header).encode()
    (at / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + b"".join(v.tobytes() for v in x.values()))
    return at


def widen(x) -> np.ndarray:
    return (np.asarray(x).astype(np.uint32) << 16).view(np.float32)


class DrafterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root, cls.x = Path(cls.tmp.name), tensors()
        out = cls.root / "d.granite"
        N.convert(write(cls.root / "src", CONFIG, cls.x), out)
        cls.file = ModelFile(str(out))
        cls.meta = json.loads(cls.file.read("meta"))
        cls.section = cls.file.read("dflash2")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def bytes_of(self, name: str) -> np.ndarray:
        t = self.meta["tensors"][name]
        return np.frombuffer(self.section, np.uint8, t["bytes"], t["offset"])

    def rounded(self, name: str) -> np.ndarray:
        """A Q8_0 projection's values."""
        cols, rows = self.meta["tensors"][name]["shape"]
        q, (scale,) = U.unpack(U.Q8_0, self.bytes_of(name).reshape(rows // 32, cols // 32, U.UNIT[U.Q8_0]))
        return (q.view(np.int8) * scale.view(np.float16).astype(np.float32)[..., None]).reshape(rows, cols)

    def near(self, name: str, want: np.ndarray):
        got, step = self.rounded(name), np.abs(want).reshape(len(want), -1, 32).max(2).repeat(32, 1) / 127
        self.assertEqual(got.shape, want.shape, name)
        self.assertTrue(np.all(np.abs(got - want) <= 0.51 * step + 1e-3 * np.abs(want)), name)

    def test_the_geometry_is_the_one_the_engine_reads(self):
        self.assertEqual(self.meta["arch"], "nemotron_h.dflash2")
        self.assertEqual(self.meta["dflash2"], {
            "layers": 2, "n_embd": E, "n_ff": F, "n_head": H, "n_kv": 2, "head_dim": D, "n_vocab": V, "eps": 1e-6, "rope_theta": 10000000, "block": 8,
            "mask_id": 9, "causal": 0, "conv_group": G, "rank": R, "top_k": 16, "targets": [1, 3], "windows": [96, N.FULL_WINDOW]})

    def test_a_card_has_its_share_of_every_projection(self):
        x = {k: widen(v) for k, v in self.x.items()}
        self.near("fc", x["fc.weight"])
        for c in range(2):
            self.near(f"context.{c}", np.concatenate([x[f"layers.{l}.self_attn.{w}_proj.weight"][c * D:(c + 1) * D] for l in range(2) for w in "kv"]))
            for l in range(2):
                a, m, half = f"layers.{l}.self_attn.", f"layers.{l}.mlp.", slice(c * 64, (c + 1) * 64)
                self.near(f"blk.{l}.attn_in.{c}", np.concatenate([x[a + "q_proj.weight"][half]] + [x[f"{a}{w}_proj.weight"][c * D:(c + 1) * D] for w in "kv"]))
                self.near(f"blk.{l}.attn_out.{c}", x[a + "o_proj.weight"][:, half])
                self.near(f"blk.{l}.ffn_in.{c}", np.concatenate([x[m + "gate_proj.weight"][half], x[m + "up_proj.weight"][half]]))
                self.near(f"blk.{l}.ffn_out.{c}", x[m + "down_proj.weight"][:, half])

    def test_the_rest_keeps_its_bits(self):
        same = {"selector_pred": "candidate_selector.predecessor_codebook", "selector_succ": "candidate_selector.successor_codebook"}
        for to, name in same.items():
            np.testing.assert_array_equal(self.bytes_of(to).view("<u2").reshape(V, R), self.x[name])
        units = {"selector": "candidate_selector.hidden_projection.weight", "blk.1.attn_conv": "layers.1.attention_conv.kernel_projection.weight",
                 "blk.0.ffn_conv": "layers.0.mlp_conv.kernel_projection.weight"}
        for to, name in units.items():
            np.testing.assert_array_equal(self.bytes_of(to).view("<u2"), U.pack_bf16(self.x[name]).reshape(-1))
        floats = {"hidden_norm": "hidden_norm.weight", "norm": "norm.weight", "blk.0.attn_norm": "layers.0.input_layernorm.weight",
                  "blk.1.ffn_norm": "layers.1.post_attention_layernorm.weight", "blk.1.q_norm": "layers.1.self_attn.q_norm.weight",
                  "blk.0.attn_base": "layers.0.attention_conv.base_kernel", "blk.1.ffn_base": "layers.1.mlp_conv.base_kernel"}
        for to, name in floats.items():
            np.testing.assert_array_equal(self.bytes_of(to).view("<f4"), widen(self.x[name]).reshape(-1))
        np.testing.assert_array_equal(self.bytes_of("k_norm").view("<f4"), np.concatenate([widen(self.x[f"layers.{l}.self_attn.k_norm.weight"]) for l in range(2)]))

    def test_a_full_disk_leaves_no_file(self):
        out = self.root / "full" / "d.granite"
        out.parent.mkdir()
        self.assertEqual(left_by_a_full_disk(lambda: N.convert(self.root / "src", out), out), [])

    def test_what_the_engine_does_not_run_is_refused(self):
        def draft(**kv):
            return CONFIG | {"dflash_config": CONFIG["dflash_config"] | kv}
        odd = [CONFIG | {"hidden_act": "gelu"}, CONFIG | {"architectures": ["Other"]}, CONFIG | {"layer_types": ["sliding_attention"]}, CONFIG | {"is_causal": True},
               CONFIG | {"rope_parameters": {"rope_type": "yarn"}}, draft(conv_kernel_size=3), draft(output_multiplier=2.0), draft(target_layer_ids=[3, 1])]
        for i, config in enumerate(odd):
            with self.assertRaises(N.S.ConvertError, msg=str(i)):
                N.geometry(config)
        more, fewer = self.x | {"layers.0.extra": self.x["norm.weight"]}, {k: v for k, v in self.x.items() if k != "norm.weight"}
        for i, x in enumerate((more, fewer)):
            out = self.root / f"odd{i}.granite"
            with self.assertRaises(N.S.ConvertError):
                N.convert(write(self.root / f"odd{i}", CONFIG, x), out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
