"""Tests for residual_edit.py: a small pack and edit, the section's bases and the meta that maps them, the copied
sections, and the refusals.

    python3 -m unittest discover -s tools/convert -p 'test_residual_edit.py'"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import residual_edit as R  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from test_gptq_pack import write_safetensors  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402

LAYERS, EMBD = 40, 2048
PREFIX = "model.language_model.layers"


def mixer(layer: int) -> str:
    return "self_attn.o_proj.weight" if (layer + 1) % 4 == 0 else "linear_attn.out_proj.weight"


class ResidualEditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rng = np.random.default_rng(5)
        self.bases = {l: np.linalg.qr(rng.standard_normal((EMBD, 2)))[0].astype(np.float32) for l in (2, 3, 5)}
        self.scales = {2: 1.5, 3: 1.5, 5: 0.75}
        self.write_edit({})
        self.write_pack({})

    def write_pack(self, over):
        meta = {"format": "granite", "name": "Small", "gguf_kv": {
            "general.architecture": "qwen4exp", "qwen4exp.block_count": LAYERS, "qwen4exp.embedding_length": EMBD,
            "qwen4exp.ple.layers": [1], **over}}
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

    def refused(self, reason="residual_edit"):
        with self.assertRaisesRegex(SystemExit, reason):
            R.convert(self.pack, self.edit, self.d / "out.granite", None)
        self.assertFalse((self.d / "out.granite").exists())
        self.assertFalse((self.d / "out.granite.partial").exists())

    def test_pack_geometry(self):
        for k, value in (("general.architecture", "other"), ("qwen4exp.ple.layers", [True]),
                         ("qwen4exp.ple.layers", [2]), ("qwen4exp.block_count", float(LAYERS)),
                         ("qwen4exp.embedding_length", EMBD // 2)):
            with self.subTest(key=k, value=value):
                self.write_pack({k: value})
                self.refused("meta: expected")

    def test_force_cannot_overwrite_inputs_or_aliases(self):
        for source in (self.pack, self.edit):
            before = source.read_bytes()
            hard = self.d / ("hard-" + source.name)
            link = self.d / ("link-" + source.name)
            hard.hardlink_to(source)
            link.symlink_to(source)
            for out in (source, hard, link):
                with self.subTest(output=out):
                    with self.assertRaisesRegex(SystemExit, "different file"):
                        R.convert(self.pack, self.edit, out, None, force=True)
                    self.assertTrue(out.samefile(source))
                    self.assertEqual(source.read_bytes(), before)
            self.assertTrue(link.is_symlink())

    def test_partial_files_are_untouched(self):
        for i, source in enumerate((self.edit, self.pack, None)):
            out = self.d / f"out{i}.granite"
            partial = self.d / f"out{i}.granite.partial"
            partial.write_bytes(source.read_bytes() if source else b"unrelated")
            before = partial.read_bytes()
            R.convert(partial if source == self.pack else self.pack, partial if source == self.edit else self.edit,
                      out, None)
            self.assertEqual(partial.read_bytes(), before)
            self.assertTrue(ModelFile(str(out)).verify("residual_edit"))

    def test_cli_requires_force_to_replace_a_previous_output(self):
        out = self.d / "out.granite"
        out.write_bytes(b"previous")
        args = ["residual_edit.py", "--pack", str(self.pack), "--edit", str(self.edit), "--out", str(out)]
        with patch.object(sys, "argv", args), self.assertRaisesRegex(SystemExit, "--force"):
            R.main()
        self.assertEqual(out.read_bytes(), b"previous")
        with patch.object(sys, "argv", args + ["--force"]):
            R.main()
        self.assertTrue(ModelFile(str(out)).verify("residual_edit"))

    def test_an_output_created_during_conversion_is_protected(self):
        out = self.d / "out.granite"
        close = ModelWriter.close

        def publish_first(writer):
            close(writer)
            out.write_bytes(b"other")

        before = set(self.d.iterdir())
        with patch.object(ModelWriter, "close", publish_first), self.assertRaisesRegex(SystemExit, "--force"):
            R.convert(self.pack, self.edit, out, None)
        self.assertEqual(out.read_bytes(), b"other")
        self.assertEqual(set(self.d.iterdir()), before | {out})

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
        self.assertIn(hashlib.sha256(self.edit.read_bytes()).hexdigest(), e["source"])
        self.assertEqual((e["section"], e["rank"]), ("residual_edit", 2))
        self.assertEqual([(x["layer"], x["scale"]) for x in e["layers"]], [(2, 1.5), (3, 1.5), (5, 0.75)])
        raw = m.read("residual_edit")
        self.assertEqual(len(raw), 3 * EMBD * 2 * 4)
        for x in e["layers"]:
            got = np.frombuffer(raw[x["offset"]:x["offset"] + EMBD * 8], np.float32).reshape(EMBD, 2)
            np.testing.assert_array_equal(got, self.bases[x["layer"]])

    def test_zero_scales_drop_only_their_layers(self):
        self.scales = {2: 0, 3: 2, 5: -0.0}
        self.write_edit({})
        out = self.d / "t.granite"
        R.convert(self.pack, self.edit, out, None)
        m = ModelFile(str(out))
        layers = json.loads(m.read("meta"))["residual_edit"]["layers"]
        self.assertEqual(layers, [{"layer": 3, "offset": 0, "scale": 2.0}])
        self.assertEqual(m.read("residual_edit"), self.bases[3].tobytes())
        self.scales[3] = 0
        self.write_edit({})
        self.refused("use the input pack")

    def test_writer_and_layer_match_the_pack_even_at_zero_scale(self):
        self.scales[2] = 0
        for layer in (0, LAYERS):
            with self.subTest(layer=layer):
                self.bases[layer], self.scales[layer] = self.bases[2], 0
                self.write_edit({})
                self.refused(f"layer {layer}:")
                del self.bases[layer]
        for layer, other in ((2, 3), (3, 2)):
            with self.subTest(mixer=mixer(other)):
                self.write_edit({f"{PREFIX}.{layer}.{mixer(layer)}.B": None,
                                 f"{PREFIX}.{layer}.{mixer(layer)}.s": None,
                                 f"{PREFIX}.{layer}.{mixer(other)}.B": ("F32", [EMBD, 2], self.bases[layer].tobytes()),
                                 f"{PREFIX}.{layer}.{mixer(other)}.s": ("F32", [1], np.float32(self.scales[layer]).tobytes())})
                self.refused("does not write")

    def test_invalid_scale_and_basis(self):
        for scale in (-0.001, 2.001, np.nan, np.inf):
            with self.subTest(scale=scale):
                self.scales[2] = scale
                self.write_edit({})
                self.refused("expected a scale")
        self.scales[2] = 0
        unit = np.eye(EMBD, 2, dtype=np.float32)
        for name, basis in (("non-unit", unit * 1.00006), ("nonfinite", unit * np.nan),
                            ("parallel", unit[:, [0, 0]]), ("zero", unit * 0)):
            with self.subTest(basis=name):
                self.bases[2] = basis
                self.write_edit({})
                self.refused("orthonormal")

    def header(self):
        data = self.edit.read_bytes()
        end = 8 + int.from_bytes(data[:8], "little")
        return json.loads(data[8:end]), data[end:]

    def write_header(self, text, data):
        raw = text.encode()
        self.edit.write_bytes(len(raw).to_bytes(8, "little") + raw + data)

    def test_ambiguous_keys_and_metadata(self):
        head, data = self.header()
        key = next(iter(head))
        self.write_header('{"' + key + '":{},' + json.dumps(head)[1:], data)
        self.refused("duplicate JSON key")
        alias = "other." + key
        a, b = head[key]["data_offsets"]
        extra = {alias: dict(head[key], data_offsets=[len(data), len(data) + b - a])}
        self.write_header(json.dumps(head | extra), data + data[a:b])
        self.refused("duplicate writer")
        self.write_header(json.dumps(head | {"__metadata__": {"a": 1}}), data)
        self.refused("metadata")
        encoded = json.dumps(head | {"__metadata__": {"format": "pt"}})
        self.write_header(encoded + " " * ((1 - len(encoded)) % 8), data)
        self.assertEqual(sorted(R.read_edit(self.edit.read_bytes())), [2, 3, 5])

    def test_tensor_layout(self):
        head, data = self.header()
        scale = f"{PREFIX}.2.{mixer(2)}.s"
        a, b = head[scale]["data_offsets"]
        for field, value in (("data_offsets", [a - 4, a]), ("data_offsets", [a, b - 1]), ("data_offsets", [a, b + 4]),
                             ("data_offsets", [float(a), b]), ("data_offsets", [a]), ("data_offsets", [-1, 3]),
                             ("shape", [True]), ("shape", [1.0]), ("dtype", "I32")):
            with self.subTest(field=field, value=value):
                changed = {scale: dict(head[scale], **{field: value})}
                self.write_header(json.dumps(head | changed), data)
                self.refused()
        self.write_header(json.dumps(head), data + b"x")
        self.refused("trailing")
        self.write_header(json.dumps(head), data[:-4])
        self.refused("extent")
        self.edit.write_bytes(b"x" * ((4 << 20) + 1))
        self.refused("exceeds")

    def test_writers_with_two_bases_are_refused(self):
        other = self.bases[3][:, ::-1].tobytes()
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
