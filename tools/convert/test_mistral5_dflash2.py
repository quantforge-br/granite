"""Tests for mistral5_dflash2.py: the rounding of a group of 32 and a tiny drafter end to end.

    python3 -m unittest discover -s tools/convert -p 'test_*.py'"""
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
import mistral5_dflash2 as D  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402

E, F, HD, HEADS, KV, RANK, VOCAB, GROUP = 128, 256, 64, 2, 1, 32, 48, 16
CONV = 2 * 4 * (E // GROUP)
CONFIG = {
    "architectures": ["DFlash2DraftModel"], "attention_bias": False, "hidden_act": "silu", "is_causal": False,
    "hidden_size": E, "intermediate_size": F, "head_dim": HD, "num_attention_heads": HEADS, "num_key_value_heads": KV,
    "num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"], "no_rope_layers": [1],
    "num_target_layers": 3, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "sliding_window": 64, "vocab_size": VOCAB,
    "dflash_config": {"block_size": 16, "conv_group_size": GROUP, "conv_kernel_size": 4, "mask_token_id": 7,
                      "selector_rank": RANK, "selector_top_k": 4, "tap_mode": "block_readout", "target_layer_ids": [0, 2]},
}


def bf16(values):
    """fp32 values rounded to BF16 (nearest even), as the 16-bit words."""
    u = np.asarray(values, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def decode(raw, codes):
    """Blocks as [n][128] values, one code at a time."""
    six = codes == "e2m3"
    b = np.frombuffer(raw, np.uint8).reshape(-1, 100 if six else 132)
    out = np.zeros((len(b), 128))
    for n, blk in enumerate(b):
        for g in range(4):
            scale = 2.0 ** (int(blk[g]) - 127)
            for i in range(32):
                if six:
                    grp = blk[4 + 24 * g:28 + 24 * g].tobytes()
                    t, j = i % 16 // 4, (0 if i < 16 else 4) + i % 4
                    bits = int.from_bytes(grp[4 * t:4 * t + 4], "little") | int.from_bytes(grp[16 + 2 * t:18 + 2 * t], "little") << 32
                    c = bits >> 6 * j & 63
                    out[n, 32 * g + i] = (-1 if c & 32 else 1) * float(D.E2M3[c & 31]) * scale
                else:
                    c = int(blk[4 + 32 * g + i])
                    out[n, 32 * g + i] = (-1 if c & 128 else 1) * float(D.E4M3[c & 127]) * scale
    return out


def checkpoint(folder, rng, cfg=CONFIG):
    """A tiny drafter's config.json and model.safetensors; returns its tensors as BF16 words."""
    taps = cfg["dflash_config"]["conv_kernel_size"]
    conv, slots = CONV // 4 * taps, len(cfg["dflash_config"]["target_layer_ids"])
    shapes = {"fc.weight": (E, slots * E), "hidden_norm.weight": (E,), "norm.weight": (E,),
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
            p + "attention_conv.kernel_projection.weight": (conv, E), p + "attention_conv.base_kernel": (2, taps, E),
            p + "mlp_conv.kernel_projection.weight": (conv, E), p + "mlp_conv.base_kernel": (2, taps, E)})
    tensors = {k: bf16(rng.normal(0, 0.05, s)) for k, s in shapes.items()}
    head, at = {}, 0
    for k, v in tensors.items():
        head[k] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [at, at + v.nbytes]}
        at += v.nbytes
    text = json.dumps(head).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(v.tobytes() for v in tensors.values()))
    (folder / "config.json").write_text(json.dumps(cfg))
    return tensors


class RoundTest(unittest.TestCase):
    def test_held_values_are_kept(self):
        for codes, table in (("e2m3", D.E2M3), ("e4m3", D.E4M3[:127])):
            grid = np.concatenate([table, -table[1:]]).astype(np.float64)
            values = (np.resize(grid, 128) * 2.0 ** -9).astype(np.float32).reshape(4, 32)
            values[:, 0] = float(table[-1]) * 2.0 ** -9   # every group's largest is the table's
            raw, err, power = D.round_groups(values, codes)
            np.testing.assert_array_equal(decode(raw, codes).reshape(4, 32), values)
            self.assertEqual(err, 0.0)
            self.assertGreater(power, 0.0)

    def test_values_round_to_the_nearest_code(self):
        rng = np.random.default_rng(3)
        values = rng.normal(0, 0.02, (64, 32)).astype(np.float32)
        values[5] = 0
        for codes, bound in (("e2m3", 0.06), ("e4m3", 0.06)):
            raw, err, power = D.round_groups(values, codes)
            got = decode(raw, codes).reshape(64, 32)
            self.assertTrue(np.all(got[5] == 0))
            self.assertLess((err / power) ** 0.5, bound)
            np.testing.assert_allclose(((got - values) ** 2).sum(), err, rtol=1e-6)
            self.assertTrue(np.all(np.abs(got).max(axis=1) <= 2 * np.abs(values).max(axis=1)))

    def test_e4m3_takes_the_smallest_scale(self):
        values = np.full((4, 32), 0.001, np.float32)
        values[:, 0] = 448.0
        raw, _, _ = D.round_groups(values, "e4m3")
        self.assertTrue(np.all(np.frombuffer(raw, np.uint8).reshape(-1, 132)[:, :4] == 127))


class ConvertTest(unittest.TestCase):
    def convert(self, codes, cfg=CONFIG):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = checkpoint(folder, rng, cfg)
            out = folder / "drafter.granite"
            count, error = D.convert(folder, out, codes)
            with self.assertRaises(FileExistsError):
                D.convert(folder, out, codes)
            f = ModelFile(str(out))
            self.assertTrue(all(f.verify(k) for k in f.names()))
            meta = json.loads(f.read("meta"))
            base = f.section("dflash2")[0]
            raw = out.read_bytes()
        return src, meta, lambda t: raw[base + t["offset"]:base + t["offset"] + t["bytes"]], count, error

    def test_file(self):
        src, meta, data, count, error = self.convert("e2m3")
        g, t = meta["dflash2"], meta["tensors"]
        self.assertEqual(meta["arch"], "mistral5.dflash2")
        self.assertEqual(count, len(t))
        self.assertEqual((g["windows"], g["rope"], g["targets"], g["target_layers"]), ([64, D.GLOBAL_WINDOW], [1, 0], [0, 2], 3))
        self.assertEqual((g["block"], g["mask_id"], g["conv_taps"], g["conv_group"], g["rank"], g["top_k"]), (16, 7, 4, GROUP, RANK, 4))
        self.assertLess(error, 0.06)
        # the norms and base kernels widened, the BF16 tensors as stored
        norm = np.frombuffer(data(t["blk.1.k_norm"]), np.float32)
        np.testing.assert_array_equal(norm, D.widen(src["layers.1.self_attn.k_norm.weight"]))
        base = np.frombuffer(data(t["blk.0.ffn_base"]), np.float32)
        np.testing.assert_array_equal(base, D.widen(src["layers.0.mlp_conv.base_kernel"]).ravel())
        self.assertEqual(t["blk.0.ffn_base"]["shape"], [E, 4, 2])
        self.assertEqual(data(t["selector_succ"]), src["candidate_selector.successor_codebook"].tobytes())
        self.assertEqual(data(t["blk.1.attn_conv"]), src["layers.1.attention_conv.kernel_projection.weight"].tobytes())
        self.assertEqual((t["selector_pred"]["type_id"], t["selector_pred"]["shape"]), (30, [RANK, VOCAB]))
        # q, k and v one matrix by rows; gate and up another
        qkv = t["blk.1.attn_qkv"]
        self.assertEqual((qkv["type"], qkv["type_id"], qkv["shape"]), ("MXFP6", 1002, [E, (HEADS + 2 * KV) * HD]))
        want = np.concatenate([D.widen(src[f"layers.1.self_attn.{n}_proj.weight"]) for n in "qkv"])
        got = decode(data(qkv), "e2m3").reshape(want.shape)
        self.assertLess(np.sqrt(((got - want) ** 2).sum() / (want.astype(np.float64) ** 2).sum()), 0.06)
        gu = t["blk.0.ffn_gate_up"]
        self.assertEqual(gu["shape"], [E, 2 * F])
        want = np.concatenate([D.widen(src["layers.0.mlp.gate_proj.weight"]), D.widen(src["layers.0.mlp.up_proj.weight"])])
        got = decode(data(gu), "e2m3").reshape(want.shape)
        self.assertLess(np.abs(got - want).max(), 0.25 * np.abs(want).max())
        self.assertEqual(t["fc"]["shape"], [2 * E, E])
        self.assertEqual(t["blk.0.ffn_down"]["shape"], [F, E])

    def test_e4m3(self):
        src, meta, data, _, error = self.convert("e4m3")
        fc = meta["tensors"]["fc"]
        self.assertEqual((fc["type"], fc["type_id"], fc["bytes"]), ("MXFP8", 46, E * (2 * E // 128) * 132))
        want = D.widen(src["fc.weight"])
        got = decode(data(fc), "e4m3").reshape(want.shape)
        self.assertLess(np.abs(got - want).max(), 0.07 * np.abs(want).max())
        self.assertLess(error, 0.03)

    def test_a_block_readout_past_the_target_is_refused(self):
        for slots, count in (([0, 3], 3), ([-1, 2], 3), ([], 3), (None, 3), (1, 3), ([0, 2], None)):
            cfg = json.loads(json.dumps(CONFIG))
            cfg["num_target_layers"], cfg["dflash_config"]["target_layer_ids"] = count, slots
            with self.subTest(slots=slots, count=count), self.assertRaises(ValueError):
                D.readouts(cfg)

    def test_a_failed_conversion_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ModelFile, "verify", return_value=False):
            checkpoint(Path(tmp), np.random.default_rng(11))
            with self.assertRaisesRegex(ValueError, "bad hash"):
                D.convert(Path(tmp), Path(tmp) / "drafter.granite")
            self.assertEqual(list(Path(tmp).glob("drafter*")), [])

    def test_a_full_disk_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint(Path(tmp), np.random.default_rng(11))
            out = Path(tmp) / "drafter.granite"
            self.assertEqual(left_by_a_full_disk(lambda: D.convert(Path(tmp), out), out), [])

    def test_causal_drafter_of_the_readouts(self):
        cfg = json.loads(json.dumps(CONFIG))
        cfg.update(is_causal=True, num_target_layers=72)
        cfg["dflash_config"].update(tap_mode="readout", target_layer_ids=[5, 21, 39, 57, 72], conv_kernel_size=2)
        src, meta, data, _, _ = self.convert("e2m3", cfg)
        g, t = meta["dflash2"], meta["tensors"]
        self.assertEqual((g["targets"], g["target_layers"], g["causal"], g["conv_taps"]), ([2, 11, 21, 31, 39], 40, 1, 4))
        self.assertEqual(t["fc"]["shape"], [5 * E, E])
        # each side's two taps, then two of zero
        base = np.frombuffer(data(t["blk.0.attn_base"]), np.float32).reshape(2, 4, E)
        np.testing.assert_array_equal(base[:, :2], D.widen(src["layers.0.attention_conv.base_kernel"]))
        self.assertFalse(base[:, 2:].any())
        conv = np.frombuffer(data(t["blk.1.ffn_conv"]), np.uint16).reshape(2, 4, -1)
        np.testing.assert_array_equal(conv[:, :2], src["layers.1.mlp_conv.kernel_projection.weight"].reshape(2, 2, -1))
        self.assertFalse(conv[:, 2:].any())

    def test_refuses_another_drafter(self):
        for change in ({"tap_mode": "hidden_states"}, {"tap_mode": "readout"}, {"conv_kernel_size": 5}):
            cfg = json.loads(json.dumps(CONFIG))
            cfg["dflash_config"].update(change)
            with self.assertRaises(ValueError):
                D.geometry(cfg)
        cfg = json.loads(json.dumps(CONFIG))
        cfg["num_target_layers"] = 72
        for slots in ([6, 72], [5, 21], [], None):   # an expert layer's input, no head, no slots
            cfg["dflash_config"].update(tap_mode="readout", target_layer_ids=slots)
            with self.assertRaises(ValueError):
                D.geometry(cfg)


if __name__ == "__main__":
    unittest.main()
