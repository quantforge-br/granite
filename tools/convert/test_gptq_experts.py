"""Tests for gptq_experts.py: a small pack and GPTQ checkpoint, the Q4_0 blobs decoded against GPTQ's own
dequantization, the copied sections, the layout and the refusals.

    python3 -m unittest discover -s tools/convert -p 'test_gptq_experts.py'"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import gptq_experts as G  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

LAYERS, EXPERTS, EMBD, FF = 2, 3, 64, 32


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    head, data = {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


def gptq_matrix(rng, n_in: int, n_out: int, zero_stored: int = 7):
    """(codes [n_in, n_out] 0..15, fp16 scales [n_in/32, n_out], the tensors of one projection)."""
    q = rng.integers(0, 16, (n_in, n_out), dtype=np.uint32)
    words = np.zeros((n_in // 8, n_out), np.uint32)
    for i in range(8):
        words |= q[i::8] << (4 * i)
    scales = (rng.standard_normal((n_in // 32, n_out)) * 0.01).astype(np.float16)
    zeros = np.zeros((n_in // 32, n_out // 8), np.uint32)
    for i in range(8):
        zeros |= np.uint32(zero_stored) << (4 * i)
    g_idx = (np.arange(n_in) // 32).astype(np.int32)
    return q, scales, {"qweight": ("I32", [n_in // 8, n_out], words.tobytes()),
                       "scales": ("F16", [n_in // 32, n_out], scales.tobytes()),
                       "qzeros": ("I32", [n_in // 32, n_out // 8], zeros.tobytes()),
                       "g_idx": ("I32", [n_in], g_idx.tobytes())}


def q4_0_decode(raw: bytes, rows: int, cols: int) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols // 32, 18)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float32)        # [rows, nb, 1]
    lo, hi = (b[:, :, 2:] & 15).astype(np.int32), (b[:, :, 2:] >> 4).astype(np.int32)
    q = np.concatenate([lo, hi], -1) - 8                                # [rows, nb, 32]
    return (q * d).reshape(rows, cols)


class GptqExpertsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        self.want = {}   # (layer, expert, proj) -> the float matrix GPTQ dequantizes to, [out, in]
        tensors = {}
        for l in range(LAYERS):
            for e in range(EXPERTS):
                for proj, n_in, n_out in (("gate", EMBD, FF), ("up", EMBD, FF), ("down", FF, EMBD)):
                    q, sc, parts = gptq_matrix(rng, n_in, n_out)
                    self.want[(l, e, proj)] = ((q.astype(np.float32) - 8) * np.repeat(sc.astype(np.float32), 32, 0)).T
                    for part, t in parts.items():
                        tensors[f"model.language_model.layers.{l}.mlp.experts.{e}.{proj}_proj.{part}"] = t
        self.ckpt = self.d / "ckpt"
        self.ckpt.mkdir()
        write_safetensors(self.ckpt / "experts.safetensors", tensors)
        self.write_config()
        meta = {"format": "granite", "name": "Small-NVFP4", "gguf_kv": {
            "general.architecture": "toy", "toy.block_count": LAYERS, "toy.expert_count": EXPERTS,
            "toy.embedding_length": EMBD, "toy.expert_feed_forward_length": FF},
            "checkpoint": {"experts": {"format": "nvfp4"}}}
        self.pack = self.d / "in.granite"
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", bytes(range(256)) * 9)
        w.add_bytes("experts", b"\x11" * (LAYERS * EXPERTS * (3 * EMBD * FF // 16 * 9 + 16)))
        w.add_bytes("experts.layout", b"# experts v6: an NVFP4 layout\n0 40 40 0 0\n")
        w.add_bytes("head_i8", b"\x7f" * 1000)
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self, **over):
        q = {"bits": 4, "group_size": 32, "sym": True, "desc_act": False, "quant_method": "gptq",
             "checkpoint_format": "gptq"}
        q.update(over)
        (self.ckpt / "config.json").write_text(json.dumps({"quantization_config": q}))

    def test_values_are_the_checkpoints(self):
        out = self.d / "out.granite"
        G.convert(self.pack, self.ckpt, out, "Small-Q4_0")
        m, src = ModelFile(str(out)), ModelFile(str(self.pack))
        self.assertEqual(m.names(), src.names())
        for sec in ("dense", "head_i8"):
            self.assertEqual(m.read(sec), src.read(sec))
            self.assertTrue(m.verify(sec))
        blob = 3 * EMBD * FF // 32 * 18
        experts = m.read("experts")
        self.assertEqual(len(experts), LAYERS * EXPERTS * blob)
        rows = [ln.split() for ln in m.read("experts.layout").decode().splitlines() if not ln.startswith("#")]
        self.assertEqual(rows, [[str(l), "2", "2", str(l * EXPERTS * blob), str(blob)] for l in range(LAYERS)])
        for l in range(LAYERS):
            for e in range(EXPERTS):
                b = experts[(l * EXPERTS + e) * blob:(l * EXPERTS + e + 1) * blob]
                gu = FF * EMBD // 32 * 18
                np.testing.assert_array_equal(q4_0_decode(b[:gu], FF, EMBD), self.want[(l, e, "gate")])
                np.testing.assert_array_equal(q4_0_decode(b[gu:2 * gu], FF, EMBD), self.want[(l, e, "up")])
                np.testing.assert_array_equal(q4_0_decode(b[2 * gu:], EMBD, FF), self.want[(l, e, "down")])
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["name"], "Small-Q4_0")
        self.assertEqual(meta["checkpoint"]["experts"]["format"], "q4_0")
        self.assertEqual(meta["checkpoint"]["experts"]["replaced"]["format"], "nvfp4")

    def test_asymmetric_or_act_order_is_refused(self):
        for over in ({"sym": False}, {"desc_act": True}, {"group_size": 128}, {"bits": 8}):
            self.write_config(**over)
            with self.assertRaises(SystemExit):
                G.convert(self.pack, self.ckpt, self.d / "out.granite", None)
            self.assertFalse((self.d / "out.granite").exists())
            self.assertFalse((self.d / "out.granite.partial").exists())

    def test_a_stored_zero_other_than_the_symmetric_one_is_refused(self):
        self.write_config(checkpoint_format="gptq_v2")   # v2 stores the zero itself: 8, the files hold 7
        with self.assertRaises(SystemExit):
            G.convert(self.pack, self.ckpt, self.d / "out.granite", None)
        self.assertFalse((self.d / "out.granite.partial").exists())


if __name__ == "__main__":
    unittest.main()
