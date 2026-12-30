"""Tests for residual_edit.py: a small pack and edit, the section's bases and the meta that maps them, the copied
sections, and the refusals.

    python3 -m unittest discover -s tools/convert -p 'test_residual_edit.py'"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import residual_edit as R  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from test_gptq_pack import write_safetensors  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402

LAYERS, EMBD = 6, 64
PREFIX = "model.language_model.layers"


def mixer(layer: int) -> str:
    return "self_attn.o_proj.weight" if (layer + 1) % 4 == 0 else "linear_attn.out_proj.weight"


class ResidualEditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rng = np.random.default_rng(5)
        self.bases = {l: rng.standard_normal((EMBD, 2)).astype(np.float32) for l in (2, 3, 5)}
        self.scales = {2: 1.5, 3: 1.5, 5: 0.75}
        self.write_edit({})
        meta = {"format": "granite", "name": "Small", "gguf_kv": {
            "general.architecture": "toy", "toy.block_count": LAYERS, "toy.embedding_length": EMBD}}
        self.pack = self.d / "in.granite"
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", bytes(range(256)) * 9)
        w.add_bytes("experts", b"\x11" * 4096)
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def write_edit(self, over: dict):
        """The edit of every writer of the layers in self.bases; `over` replaces or (None) drops tensors by name."""
        t = {}
        for l, b in self.bases.items():
            for weight in (mixer(l), "mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight"):
                t[f"{PREFIX}.{l}.{weight}.B"] = ("F32", [EMBD, 2], b.tobytes())
                t[f"{PREFIX}.{l}.{weight}.s"] = ("F32", [1], np.float32(self.scales[l]).tobytes())
        for k, v in over.items():
            if v is None:
                t.pop(k)
            else:
                t[k] = v
        self.edit = self.d / "edit.safetensors"
        write_safetensors(self.edit, t)

    def refused(self):
        with self.assertRaises(SystemExit):
            R.convert(self.pack, self.edit, self.d / "out.granite", None)
        self.assertFalse((self.d / "out.granite").exists())
        self.assertFalse((self.d / "out.granite.partial").exists())

    def test_a_full_disk_leaves_no_file(self):
        out = self.d / "out.granite"
        self.assertEqual(left_by_a_full_disk(lambda: R.convert(self.pack, self.edit, out, None), out), [])

    def test_the_bases_and_their_map(self):
        out = self.d / "out.granite"
        R.convert(self.pack, self.edit, out, "Small-Edited")
        m, src = ModelFile(str(out)), ModelFile(str(self.pack))
        self.assertEqual(m.names(), src.names() + ["residual_edit"])
        for sec in ("dense", "experts"):
            self.assertEqual(m.read(sec), src.read(sec))
        for sec in m.names():
            self.assertTrue(m.verify(sec))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["name"], "Small-Edited")
        e = meta["residual_edit"]
        self.assertEqual((e["section"], e["rank"]), ("residual_edit", 2))
        self.assertEqual([(x["layer"], x["scale"]) for x in e["layers"]], [(2, 1.5), (3, 1.5), (5, 0.75)])
        raw = m.read("residual_edit")
        self.assertEqual(len(raw), 3 * EMBD * 2 * 4)
        for x in e["layers"]:
            got = np.frombuffer(raw[x["offset"]:x["offset"] + EMBD * 8], np.float32).reshape(EMBD, 2)
            np.testing.assert_array_equal(got, self.bases[x["layer"]])

    def test_writers_with_two_bases_are_refused(self):
        other = (self.bases[3] * 2).tobytes()
        self.write_edit({f"{PREFIX}.3.mlp.experts.down_proj.B": ("F32", [EMBD, 2], other)})
        self.refused()

    def test_a_layer_without_one_of_its_writers_is_refused(self):
        self.write_edit({f"{PREFIX}.2.mlp.shared_expert.down_proj.weight.B": None,
                         f"{PREFIX}.2.mlp.shared_expert.down_proj.weight.s": None})
        self.refused()

    def test_an_edit_of_another_weight_is_refused(self):
        self.write_edit({f"{PREFIX}.2.self_attn.q_proj.weight.B": ("F32", [EMBD, 2], self.bases[2].tobytes()),
                         f"{PREFIX}.2.self_attn.q_proj.weight.s": ("F32", [1], np.float32(1.5).tobytes())})
        self.refused()

    def test_a_basis_of_another_rank_is_refused(self):
        b3 = np.zeros((EMBD, 3), np.float32).tobytes()
        self.write_edit({f"{PREFIX}.5.{w}.B": ("F32", [EMBD, 3], b3)
                         for w in (mixer(5), "mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight")})
        self.refused()

    def test_an_edited_pack_is_refused(self):
        once = self.d / "once.granite"
        R.convert(self.pack, self.edit, once, None)
        with self.assertRaises(SystemExit):
            R.convert(once, self.edit, self.d / "twice.granite", None)


if __name__ == "__main__":
    unittest.main()
