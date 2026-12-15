"""GSQ tensor-major input to Granite's layer/expert/projection order."""
import io
import unittest
from types import SimpleNamespace

import gsq_pack
from gguf_reader import TensorInfo


class TestGSQ(unittest.TestCase):
    def setUp(self):
        self.g = SimpleNamespace(tensors=[], data_start=3)
        self.source = bytearray(b"hdr")
        self.expected = bytearray()
        for layer, (gu, down) in enumerate(((16, 21), (21, 22))):
            expert = [bytearray(), bytearray()]
            for proj in ("down", "up", "gate"):
                ty = down if proj == "down" else gu
                shape = [256, 512, 2] if proj == "down" else [512, 256, 2]
                t = TensorInfo(f"blk.{layer}.ffn_{proj}_exps.weight", shape, ty,
                               {16: "IQ2_XXS", 21: "IQ3_S", 22: "IQ2_S"}[ty], len(self.source) - 3)
                self.g.tensors.append(t)
                for e in range(2):
                    part = bytes([len(self.g.tensors) * 2 + e]) * (t.expected_bytes() // 2)
                    self.source.extend(part)
                    expert[e][:0] = part
            self.expected.extend(b"".join(expert))

    def test_mixed(self):
        layout, spans, n = gsq_pack.plan(self.g, 2, 2, 512, 256)
        self.assertEqual(n, len(self.expected))
        self.assertEqual(layout.splitlines()[1:], [b"0 16 21 0 123904", b"1 21 22 247808 154624"])
        self.assertEqual(b"".join(gsq_pack.chunks(io.BytesIO(self.source), spans, 2)), self.expected)
        with self.assertRaises(EOFError):
            list(gsq_pack.chunks(io.BytesIO(self.source[:-1]), spans, 2))

    def test_refuse(self):
        with self.assertRaisesRegex(ValueError, "malformed"):
            gsq_pack.plan(self.g, 2, 2, 256, 512)
        self.g.tensors[1].type_id = 21
        with self.assertRaisesRegex(ValueError, "types differ"):
            gsq_pack.plan(self.g, 2, 2, 512, 256)
