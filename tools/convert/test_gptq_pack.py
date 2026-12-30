"""Tests for gptq_pack.py: a small pack and GPTQ checkpoint, the Q4_0 blobs and the head_i4 section decoded against
GPTQ's own dequantization, the copied sections, the layout and the refusals.

    python3 -m unittest discover -s tools/convert -p 'test_gptq_pack.py'"""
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
import gptq_pack as G  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402

LAYERS, EXPERTS, EMBD, FF, VOCAB = 2, 3, 64, 32, 96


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


def head_i4_decode(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """head_i4's codes [rows / 32][cols / 32][32][16] and fp16 scales [rows / 32][cols / 32][32] as [rows, cols]."""
    nb, codes = cols // 32, rows * cols // 2
    c = np.frombuffer(raw[:codes], np.uint8).reshape(rows // 32, nb, 32, 16).transpose(0, 2, 1, 3).reshape(rows, nb, 16)
    d = np.frombuffer(raw[codes:], np.float16).reshape(rows // 32, nb, 32).transpose(0, 2, 1).reshape(rows, nb, 1)
    q = np.concatenate([(c & 15).astype(np.int32), (c >> 4).astype(np.int32)], -1) - 8
    return (q * d.astype(np.float32)).reshape(rows, cols)


class GptqPackTest(unittest.TestCase):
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
        q, sc, parts = gptq_matrix(rng, EMBD, VOCAB)
        self.want_head = ((q.astype(np.float32) - 8) * np.repeat(sc.astype(np.float32), 32, 0)).T
        for part, t in parts.items():
            tensors[f"lm_head.{part}"] = t
        self.ckpt = self.d / "ckpt"
        self.ckpt.mkdir()
        write_safetensors(self.ckpt / "experts.safetensors", tensors)
        self.write_config()
        meta = {"format": "granite", "name": "Small-NVFP4", "gguf_kv": {
            "general.architecture": "toy", "toy.block_count": LAYERS, "toy.expert_count": EXPERTS,
            "toy.embedding_length": EMBD, "toy.expert_feed_forward_length": FF},
            "checkpoint": {"experts": {"format": "nvfp4"}},
            "head_i8": {"section": "head_i8", "in": EMBD, "out": VOCAB, "scales_offset": EMBD * VOCAB,
                        "from": "the checkpoint's BF16 lm_head.weight, rounded once"}}
        self.pack = self.d / "in.granite"
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", bytes(range(256)) * 9)
        w.add_bytes("experts", b"\x11" * (LAYERS * EXPERTS * (3 * EMBD * FF // 16 * 9 + 16)))
        w.add_bytes("experts.layout", b"# experts v6: an NVFP4 layout\n0 40 40 0 0\n")
        w.add_bytes("head_i8", b"\x7f" * (EMBD * VOCAB + 4 * VOCAB))
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def write_config(self, **over):
        q = {"bits": 4, "group_size": 32, "sym": True, "desc_act": False, "quant_method": "gptq",
             "checkpoint_format": "gptq"}
        q.update(over)
        q = {k: v for k, v in q.items() if v is not None}
        (self.ckpt / "config.json").write_text(json.dumps({"quantization_config": q}))

    def test_values_are_the_checkpoints(self):
        out = self.d / "out.granite"
        G.convert(self.pack, self.ckpt, out, "Small-Q4_0")
        m, src = ModelFile(str(out)), ModelFile(str(self.pack))
        self.assertEqual(m.names(), [n if n != "head_i8" else "head_i4" for n in src.names()])
        for sec in ("dense",):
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
        head = m.read("head_i4")
        self.assertTrue(m.verify("head_i4"))
        self.assertEqual(len(head), VOCAB * EMBD // 2 + VOCAB * EMBD // 32 * 2)
        np.testing.assert_array_equal(head_i4_decode(head, VOCAB, EMBD), self.want_head)
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["name"], "Small-Q4_0")
        self.assertEqual(meta["checkpoint"]["experts"]["format"], "q4_0")
        self.assertEqual(meta["checkpoint"]["experts"]["replaced"]["format"], "nvfp4")
        self.assertNotIn("head_i8", meta)
        h = meta["head_i4"]
        self.assertEqual((h["in"], h["out"], h["group"], h["scales_offset"], h["bytes"]),
                         (EMBD, VOCAB, 32, VOCAB * EMBD // 2, len(head)))
        self.assertEqual(meta["checkpoint"]["head"]["replaced"]["section"], "head_i8")

    def test_a_converted_pack_converts_again_to_the_same_sections(self):
        once, twice = self.d / "once.granite", self.d / "twice.granite"
        G.convert(self.pack, self.ckpt, once, None)
        chunk, G.CHUNK = G.CHUNK, 32   # the second pass unpacks the head 32 rows at a time
        try:
            G.convert(once, self.ckpt, twice, None)
        finally:
            G.CHUNK = chunk
        a, b = ModelFile(str(once)), ModelFile(str(twice))
        self.assertEqual(a.names(), b.names())
        for sec in ("experts", "experts.layout", "head_i4", "dense"):
            self.assertEqual(a.read(sec), b.read(sec))

    def tensors(self) -> dict:
        p = self.ckpt / "experts.safetensors"
        head, base = G.S.read_safetensors_header(p)
        raw = p.read_bytes()
        return {k: (v["dtype"], v["shape"], raw[base + v["data_offsets"][0]:base + v["data_offsets"][1]])
                for k, v in head.items()}

    def test_autoround_experts_keep_the_packs_head(self):
        """AutoRound's experts alone: no lm_head, no g_idx, the drafter's experts beside the model's."""
        t = {k: v for k, v in self.tensors().items() if not k.startswith("lm_head.") and not k.endswith(".g_idx")}
        first = "model.language_model.layers.0.mlp.experts.0."
        t |= {"mtp.layers.0.mlp.experts.0." + k[len(first):]: t[first.replace("experts.0", "experts.1") + k[len(first):]]
              for k in list(t) if k.startswith(first)}
        write_safetensors(self.ckpt / "experts.safetensors", t)
        own = {"model.language_model.layers.0.mlp.shared_expert_gate": {"bits": 16}}
        autoround = dict(quant_method="auto-round", packing_format="auto_round:auto_gptq", data_type="int",
                         desc_act=None, checkpoint_format=None)
        out = self.d / "out.granite"
        self.write_config(**autoround, extra_config=own)
        G.convert(self.pack, self.ckpt, out, "Small-W4G32")
        m, src = ModelFile(str(out)), ModelFile(str(self.pack))
        self.assertEqual(m.names(), src.names())
        self.assertEqual(m.read("head_i8"), src.read("head_i8"))
        blob, gu = 3 * EMBD * FF // 32 * 18, FF * EMBD // 32 * 18
        experts = m.read("experts")
        for (l, e, proj), want in self.want.items():
            b = experts[(l * EXPERTS + e) * blob:][:blob]
            at = {"gate": 0, "up": gu, "down": 2 * gu}[proj]
            np.testing.assert_array_equal(q4_0_decode(b[at:at + gu], *want.shape), want)
        meta, before = json.loads(m.read("meta")), json.loads(src.read("meta"))
        self.assertEqual(meta["head_i8"], before["head_i8"])
        self.assertNotIn("head", meta["checkpoint"])
        self.assertIn("AutoRound int4", meta["checkpoint"]["experts"]["source"])
        # another packing, or an expert with settings of its own, is another format
        for over in (dict(packing_format="auto_round:auto_awq"), dict(data_type="nv_fp4"),
                     dict(extra_config={first + "up_proj": {"bits": 8}})):
            self.write_config(**(autoround | over))
            with self.assertRaises(SystemExit):
                G.convert(self.pack, self.ckpt, self.d / "other.granite", None)

    def test_part_of_a_head_is_refused(self):
        whole = self.tensors() | {"lm_head.g_idx": ("I32", [EMBD], (np.arange(EMBD, dtype=np.int32) // 32).tobytes())}
        for left in ({"lm_head.qweight", "lm_head.qzeros"}, {"lm_head.g_idx"}):
            write_safetensors(self.ckpt / "experts.safetensors",
                              {k: v for k, v in whole.items() if not k.startswith("lm_head.") or k in left})
            with self.assertRaises(SystemExit):
                G.convert(self.pack, self.ckpt, self.d / "out.granite", None)
            self.assertFalse((self.d / "out.granite.partial").exists())

    def test_a_full_disk_leaves_no_file(self):
        out = self.d / "out.granite"
        self.assertEqual(left_by_a_full_disk(lambda: G.convert(self.pack, self.ckpt, out, None), out), [])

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
