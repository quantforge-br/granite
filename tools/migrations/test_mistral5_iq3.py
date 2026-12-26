"""The routed expert importer: a small pack end to end, malformed input and output safety."""
import array
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mistral5_iq3 as imp


class ImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "base.granite"
        self.iq = Path(tmp.name) / "iq.gguf"
        self.iq.write_bytes(b"broken")
        self.out = Path(tmp.name) / "out.granite"

    def test_bad_source_digest(self):
        with self.assertRaisesRegex(ValueError, "SHA256"):
            imp.convert(self.src, self.iq, self.out)
        self.assertFalse(self.out.exists())

    def test_short_read(self):
        with self.iq.open("rb") as f, self.assertRaisesRegex(ValueError, "short read"):
            imp.read_at(f, 1, 6)

    def test_preserves_output(self):
        self.out.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            imp.convert(self.src, self.iq, self.out)
        self.assertEqual(self.out.read_bytes(), b"keep")

    def test_bad_pack_hash(self):
        with patch.object(imp, "IQ_SHA", imp.hashlib.sha256(b"broken").hexdigest()), \
                patch.object(imp, "GGUFFile"), patch.object(imp, "ModelFile") as pack:
            pack.return_value.names.return_value = ["experts"]
            pack.return_value.verify.return_value = False
            with self.assertRaisesRegex(ValueError, "invalid hash for experts"):
                imp.convert(self.src, self.iq, self.out)
        self.assertFalse(self.out.exists())


class PackTest(unittest.TestCase):
    """Two experts a layer of one block a role, 28 MoE layers after as many mixers."""
    EXPERTS, MX = 2, 8

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        size = self.EXPERTS * 3072
        self.bf16 = [array.array("H", [(7 * i + layer) & 0x7FFF for i in range(size)]) for layer in range(28)]
        self.types = [((16, 18, 21)[layer % 3], (22, 21, 18)[layer % 3]) for layer in range(28)]
        meta = {"arch": "mistral5", "gguf_kv": {"mistral5.layer_pattern": "ME" * 28}, "tensors": {
            f"blk.{2 * layer}.moe_router": {"offset": 2 * size * layer, "bytes": 2 * size} for layer in range(28)}}
        old = "".join(f"{layer} 18 18 {4 * layer} 2\n" for layer in range(28)) + f"28 39 39 112 {self.MX}\n"
        w = imp.ModelWriter(str(self.dir / "base.granite"))
        w.add_bytes("meta", json.dumps(meta).encode())
        w.add_bytes("gguf", b"".join(a.tobytes() for a in self.bf16))
        w.add_bytes("experts.layout", old.encode())
        w.add_bytes("experts", bytes(112) + b"m" * (self.MX * self.EXPERTS))
        w.close()

    def convert(self, cut=0):
        """The import, the last `cut` bytes of the GGUF missing."""
        data, tensors = bytearray(), []

        def add(name, type_id, shape, body):
            tensors.append(SimpleNamespace(name=name, type_id=type_id, shape=shape, offset=len(data),
                                           expected_bytes=lambda: len(body)))
            data.extend(body)
        for layer, (up, down) in enumerate(self.types):
            add(f"blk.{layer}.ffn_gate_inp.weight", 0, [3072, self.EXPERTS],
                array.array("H", [v for x in self.bf16[layer] for v in (0, x)]).tobytes())
            for role, t, shape in (("up", up, [768, 4096]), ("down", down, [4096, 768])):
                add(f"blk.{layer}.ffn_{role}_exps.weight", t, [*shape, self.EXPERTS],
                    b"".join(bytes([layer, e, t]) * (imp.BLOCK_BYTES[t] // 3) + bytes(imp.BLOCK_BYTES[t] % 3)
                             for e in range(self.EXPERTS)))
        data = data[:len(data) - cut]
        gguf = self.dir / "iq.gguf"
        gguf.write_bytes(data)
        with patch.object(imp, "GGUFFile", lambda _: SimpleNamespace(tensors=tensors, data_start=0)), \
                patch.object(imp, "IQ_SHA", imp.hashlib.sha256(data).hexdigest()), patch.object(imp, "MX", self.MX), \
                patch.object(imp, "N", self.EXPERTS), patch.object(imp, "BLOCKS", 1):
            imp.convert(self.dir / "base.granite", gguf, self.dir / "out.granite")
        return imp.ModelFile(str(self.dir / "out.granite"))

    def test_keeps_each_layers_types_and_blocks(self):
        out = self.convert()
        lines = [list(map(int, l.split())) for l in out.read("experts.layout").decode().splitlines()[1:]]
        self.assertEqual([tuple(l[1:3]) for l in lines], [*self.types, (39, 39)])
        experts, at = out.read("experts"), 0
        for layer, up, down, offset, size in lines[:-1]:
            self.assertEqual((offset, size), (at, imp.BLOCK_BYTES[up] + imp.BLOCK_BYTES[down]))
            for e in range(self.EXPERTS):
                blob = experts[at:at + size]
                self.assertEqual((blob[:3], blob[imp.BLOCK_BYTES[up]:][:3]), (bytes([layer, e, up]), bytes([layer, e, down])))
                at += size
        self.assertEqual(experts[at:], b"m" * (self.MX * self.EXPERTS))

    def test_another_order_of_layers(self):
        self.bf16[3], self.bf16[4] = self.bf16[4], self.bf16[3]
        with self.assertRaisesRegex(ValueError, "router mismatch at sublayer 7"):
            self.convert()

    def test_a_type_without_a_kernel(self):
        self.types[5] = (22, 18)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.convert()

    def test_a_failure_while_writing_leaves_no_file(self):
        with self.assertRaisesRegex(ValueError, "short read"):
            self.convert(cut=1)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["base.granite", "iq.gguf"])
