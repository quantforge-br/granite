"""Tests for inkling2_dflash2.py: a tiny drafter end to end, and the drafters it refuses.

    python3 -m unittest discover -s tools/convert -p 'test_*.py'"""
import copy
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import inkling2_dflash2 as D  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402

E, F, HD, HEADS, KV, RANK, VOCAB, GROUP = 128, 256, 64, 2, 1, 32, 48, 16
CONV = 4 * (E // GROUP)
CONFIG = {
    "architectures": ["DFlash2DraftModel"], "attention_bias": False, "hidden_act": "silu", "is_causal": False,
    "hidden_size": E, "intermediate_size": F, "head_dim": HD, "num_attention_heads": HEADS, "num_key_value_heads": KV,
    "num_hidden_layers": 2, "layer_types": ["sliding_attention"] * 2, "num_target_layers": 3, "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 64, "vocab_size": VOCAB,
    "dflash_config": {"block_size": 8, "conv_group_size": GROUP, "conv_kernel_size": 2, "mask_token_id": 7,
                      "final_logit_softcapping": 30.0, "selector_softcap_mode": "after_correction",
                      "selector_rank": RANK, "selector_top_k": 4, "target_layer_ids": [0, 3]},
}


def checkpoint(folder, config=CONFIG, extra=None):
    """A tiny drafter's config.json and model.safetensors; returns its tensors as BF16 words."""
    shapes = {"fc.weight": (E, 2 * E), "hidden_norm.weight": (E,), "norm.weight": (E,),
              "candidate_selector.hidden_projection.weight": (RANK, E),
              "candidate_selector.predecessor_codebook": (VOCAB, RANK), "candidate_selector.successor_codebook": (VOCAB, RANK)}
    for l in range(2):
        p = f"layers.{l}."
        shapes.update({
            p + "input_layernorm.weight": (E,), p + "post_attention_layernorm.weight": (E,),
            p + "self_attn.q_norm.weight": (HD,), p + "self_attn.k_norm.weight": (HD,),
            p + "self_attn.q_proj.weight": (HEADS * HD, E), p + "self_attn.k_proj.weight": (KV * HD, E),
            p + "self_attn.v_proj.weight": (KV * HD, E), p + "self_attn.o_proj.weight": (E, HEADS * HD),
            p + "mlp.gate_proj.weight": (F, E), p + "mlp.up_proj.weight": (F, E), p + "mlp.down_proj.weight": (E, F),
            p + "attention_conv.kernel_projection.weight": (CONV, E), p + "attention_conv.base_kernel": (2, 2, E),
            p + "mlp_conv.kernel_projection.weight": (CONV, E), p + "mlp_conv.base_kernel": (2, 2, E)})
    shapes.update(extra or {})
    rng = np.random.default_rng(11)
    # any finite BF16 word: the converter keeps the bits
    tensors = {k: (rng.integers(0, 0x7F00, s) | rng.integers(0, 2, s) << 15).astype(np.uint16) for k, s in shapes.items()}
    head, at = {"__metadata__": {"format": "pt"}}, 0
    for k, v in tensors.items():
        head[k] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [at, at + v.nbytes]}
        at += v.nbytes
    text = json.dumps(head).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(v.tobytes() for v in tensors.values()))
    (folder / "config.json").write_text(json.dumps(config))
    return tensors


class ConvertTest(unittest.TestCase):
    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = checkpoint(folder)
            out = folder / "drafter.granite"
            count = D.convert(folder, out)
            with self.assertRaises(FileExistsError):
                D.convert(folder, out)
            f = ModelFile(str(out))
            self.assertTrue(all(f.verify(k) for k in f.names()))
            meta = json.loads(f.read("meta"))
            base = f.section("dflash2")[0]
            raw = out.read_bytes()
        g, t = meta["dflash2"], meta["tensors"]
        data = lambda n: raw[base + t[n]["offset"]:base + t[n]["offset"] + t[n]["bytes"]]
        self.assertEqual(meta["arch"], "inkling2.dflash2")
        self.assertEqual(count, len(t))
        self.assertEqual(count, len(src))
        self.assertEqual({k["section"] for k in t.values()}, {"dflash2"})
        self.assertEqual((g["window"], g["targets"], g["target_layers"], g["rope_theta"], g["softcap"]), (64, [0, 3], 3, 10000.0, 30.0))
        self.assertEqual((g["block"], g["mask_id"], g["conv_taps"], g["conv_group"], g["rank"], g["top_k"]), (8, 7, 2, GROUP, RANK, 4))
        # the matrices bit for bit, the norms and base kernels widened
        same = {"fc.weight": "fc.weight", "selector_succ.weight": "candidate_selector.successor_codebook",
                "selector_pred.weight": "candidate_selector.predecessor_codebook",
                "blk.1.attn_output.weight": "layers.1.self_attn.o_proj.weight", "blk.0.ffn_gate.weight": "layers.0.mlp.gate_proj.weight",
                "blk.0.ffn_up.weight": "layers.0.mlp.up_proj.weight", "blk.1.attn_conv.weight": "layers.1.attention_conv.kernel_projection.weight"}
        for to, name in same.items():
            self.assertEqual(data("dflash2." + to), src[name].tobytes(), to)
            self.assertEqual((t["dflash2." + to]["type_id"], t["dflash2." + to]["shape"]), (30, list(src[name].shape)[::-1]))
        wide = {"blk.1.attn_k_norm.weight": "layers.1.self_attn.k_norm.weight", "blk.0.ffn_conv.base": "layers.0.mlp_conv.base_kernel",
                "hidden_norm.weight": "hidden_norm.weight"}
        for to, name in wide.items():
            np.testing.assert_array_equal(np.frombuffer(data("dflash2." + to), np.uint32), src[name].ravel().astype(np.uint32) << 16)
        self.assertEqual(t["dflash2.blk.0.ffn_conv.base"]["shape"], [E, 2, 2])

    def test_a_failed_conversion_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ModelFile, "verify", return_value=False):
            checkpoint(Path(tmp))
            with self.assertRaisesRegex(ValueError, "bad hash"):
                D.convert(Path(tmp), Path(tmp) / "drafter.granite")
            self.assertEqual(list(Path(tmp).glob("drafter*")), [])

    def test_a_full_disk_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint(Path(tmp))
            out = Path(tmp) / "drafter.granite"
            self.assertEqual(left_by_a_full_disk(lambda: D.convert(Path(tmp), out), out), [])

    def refused(self, change=None, extra=None):
        cfg = copy.deepcopy(CONFIG)
        if change:
            change(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checkpoint(folder, cfg, extra)
            with self.assertRaises(ValueError):
                D.convert(folder, folder / "drafter.granite")
            self.assertFalse((folder / "drafter.granite").exists())

    def test_other_drafters_are_refused(self):
        self.refused(lambda c: c.update(is_causal=True))
        self.refused(lambda c: c.update(layer_types=["sliding_attention", "full_attention"]))
        self.refused(lambda c: c["dflash_config"].update(selector_softcap_mode="before_correction"))
        self.refused(lambda c: c["rope_parameters"].update(rope_type="yarn"))
        self.refused(lambda c: c.update(hidden_size=2 * E))
        self.refused(extra={"embed_tokens.weight": (VOCAB, E)})


if __name__ == "__main__":
    unittest.main()
