"""Tests for mistral5_mxfp6.py: the rounding, the group layout and a tiny pack end to end.

    python3 -m unittest discover -s tools/migrations -p 'test_*.py'"""
import json
import resource
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mistral5_mxfp6 as M  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter  # noqa: E402


def e4m3_code(v):
    """The E4M3 code of a magnitude it holds exactly."""
    return int(np.flatnonzero(M.E4M3[:127] == np.float32(v))[0])


def mxfp8(values, scale):
    """[n][32] values as MXFP8 blocks under one scale byte: every value / 2^(scale - 127) is an E4M3 value."""
    v = np.asarray(values, np.float64).reshape(-1, 128) / 2.0 ** (scale - 127)
    out = np.empty((len(v), 132), np.uint8)
    out[:, :4] = scale
    out[:, 4:] = [[e4m3_code(abs(x)) | (128 if x < 0 or (x == 0 and np.signbit(x)) else 0) for x in row] for row in v]
    return out.tobytes()


def decode(raw):
    """MXFP6 blocks as [n][128] values, one code at a time."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, 100)
    out = np.zeros((len(b), 128))
    for n, blk in enumerate(b):
        for g in range(4):
            grp = blk[4 + 24 * g:28 + 24 * g].tobytes()
            for i in range(32):
                t, j = i % 16 // 4, (0 if i < 16 else 4) + i % 4
                bits = int.from_bytes(grp[4 * t:4 * t + 4], "little") | int.from_bytes(grp[16 + 2 * t:18 + 2 * t], "little") << 32
                c = bits >> 6 * j & 63
                out[n, 32 * g + i] = (-1 if c & 32 else 1) * float(M.E2M3[c & 31]) * 2.0 ** (int(blk[g]) - 127)
    return out


class RoundTest(unittest.TestCase):
    def test_group_layout(self):
        codes = np.arange(64, dtype=np.uint8).reshape(2, 32)[:, ::-1] % 64
        raw = np.zeros((2, 100), np.uint8)
        raw[:, :4] = 130
        raw[0, 4:28], raw[1, 4:28] = M.pack_groups(codes)
        got = decode(raw.tobytes())[:, :32]
        want = [[(-1 if c & 32 else 1) * float(M.E2M3[c & 31]) * 8 for c in row] for row in codes]
        np.testing.assert_array_equal(got, want)

    def test_held_values_are_kept(self):
        grid = np.concatenate([M.E2M3, -M.E2M3[1:], [7.5]]).astype(np.float64)
        values = np.tile(grid, 2)[:128] * 2.0 ** -9
        raw, err, power = M.round_blocks(mxfp8(values, 121))
        self.assertEqual(err, 0)
        self.assertGreater(power, 0)
        np.testing.assert_array_equal(decode(raw)[0], values)

    def test_nearest_under_the_better_scale(self):
        rng = np.random.default_rng(3)
        codes = rng.integers(0, 127, (64, 128), dtype=np.uint8) | rng.integers(0, 2, (64, 128), dtype=np.uint8) << 7
        raw8 = np.concatenate([rng.integers(100, 140, (64, 4), dtype=np.uint8), codes], axis=1).tobytes()
        raw, err, power = M.round_blocks(raw8)
        b = np.frombuffer(raw8, np.uint8).reshape(-1, 132)
        ref = (np.where(b[:, 4:] & 128, -1.0, 1.0) * M.E4M3[b[:, 4:] & 127]).reshape(-1, 4, 32) * 2.0 ** (b[:, :4, None].astype(int) - 127)
        got = decode(raw).reshape(-1, 4, 32)
        unit = 2.0 ** (np.frombuffer(raw, np.uint8).reshape(-1, 100)[:, :4, None].astype(int) - 127)
        self.assertTrue(np.all(np.abs(got - ref) <= 0.25 * unit))
        self.assertTrue(np.all(np.abs(ref).max(axis=2, keepdims=True) <= 7.5 * unit + 0.25 * unit))
        self.assertAlmostEqual(err, float(((got - ref) ** 2).sum()), delta=1e-6 * power)

    def test_the_better_scale_wins_at_every_scale(self):
        # the largest value is just past the lower scale's range, and that scale holds the others exactly
        codes = np.random.default_rng(4).integers(96, 104, (64, 4, 32), dtype=np.uint8)
        codes[:, :, 0] = 120

        def rounded(scale):
            raw, err, power = M.round_blocks(np.insert(codes.reshape(64, 128), [0] * 4, scale, axis=1).tobytes())
            blocks = np.frombuffer(raw, np.uint8).reshape(64, 100)
            return blocks[:, :4].astype(int) - scale, blocks[:, 4:], err / power

        shift, body, error = rounded(127)
        self.assertEqual(sorted(set(shift.flat)), [5, 6])
        for scale in (40, 47, 185, 200):
            with self.subTest(scale=scale):
                far = rounded(scale)
                np.testing.assert_array_equal(far[0], shift)
                np.testing.assert_array_equal(far[1], body)
                self.assertAlmostEqual(far[2], error, places=12)

    def test_zero_group_and_negative_zero(self):
        values = np.zeros(128)
        values[40] = -0.0
        values[64] = 3.0
        raw, err, _ = M.round_blocks(mxfp8(values, 127))
        blk = np.frombuffer(raw, np.uint8)
        self.assertEqual(list(blk[:2]), [127, 127])
        self.assertFalse(blk[4:52].any())
        self.assertEqual(err, 0)

    def test_nan_code_refused(self):
        raw = bytearray(132)
        raw[0:4] = bytes([127] * 4)
        raw[9] = 0xFF
        with self.assertRaisesRegex(ValueError, "NaN"):
            M.round_blocks(bytes(raw))


class ConvertTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "base.granite"
        self.out = Path(tmp.name) / "out.granite"
        rng = np.random.default_rng(5)

        def blocks(n):
            b = rng.integers(0, 127, (n, 132), dtype=np.uint8)
            b[:, :4] = rng.integers(110, 130, (n, 4))
            return b.tobytes()

        self.data = {"blk.0.norm": ("F32", 0, [4], rng.bytes(16)), "blk.0.gdp_in": ("MXFP8", 46, [256, 16], blocks(32)),
                     "mtp.attn_out": ("MXFP8", 46, [128, 16], blocks(16)), "output": ("MXFP8", 46, [128, 32], blocks(32))}
        w = ModelWriter(str(self.src))
        w.add_bytes("experts", rng.bytes(1000))
        offs = w.add_parts("gguf", [d[3] for d in self.data.values()])
        tensors = {n: {"type": d[0], "type_id": d[1], "shape": d[2], "bytes": len(d[3]), "offset": o, "how": "x"}
                   for (n, d), o in zip(self.data.items(), offs)}
        w.add_bytes("meta", json.dumps({"arch": "mistral5", "tensors": tensors, "checkpoint": {"x": "y"}}).encode())
        w.close()

    def test_rounds_blocks_and_head_only(self):
        count, error = M.convert(self.src, self.out)
        self.assertEqual(count, 2)
        self.assertTrue(0 < error < 0.05)
        pack = ModelFile(str(self.out))
        self.assertEqual(pack.names(), ["experts", "gguf", "meta"])
        self.assertEqual(pack.read("experts"), ModelFile(str(self.src)).read("experts"))
        meta = json.loads(pack.read("meta"))
        self.assertIn("mxfp6", meta["checkpoint"])
        blob = pack.read("gguf")
        end = 0
        for name, (kind, type_id, shape, raw) in self.data.items():
            t = meta["tensors"][name]
            got = blob[t["offset"]:t["offset"] + t["bytes"]]
            self.assertEqual(t["offset"] % TENSOR_ALIGN, 0)
            self.assertGreaterEqual(t["offset"], end)
            end = t["offset"] + t["bytes"]
            self.assertEqual(t["shape"], shape)
            if name in ("blk.0.gdp_in", "output"):
                self.assertEqual((t["type"], t["type_id"], t["how"]), ("MXFP6", 1002, "mxfp6"))
                self.assertEqual(got, M.round_blocks(raw)[0])
            else:
                self.assertEqual((t["type"], t["type_id"], t["how"], got), (kind, type_id, "x", raw))

    def test_preserves_output(self):
        self.out.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            M.convert(self.src, self.out)
        self.assertEqual(self.out.read_bytes(), b"keep")

    def test_bad_pack_hash(self):
        with self.src.open("r+b") as f:
            f.seek(ModelFile(str(self.src)).section("experts")[0])
            f.write(b"\xff\xfe")
        with self.assertRaisesRegex(ValueError, "invalid hash for experts"):
            M.convert(self.src, self.out)
        self.assertFalse(self.out.exists())

    def test_a_full_disk_leaves_no_file(self):
        M.convert(self.src, self.out)
        size = self.out.stat().st_size
        self.out.unlink()
        limits = resource.getrlimit(resource.RLIMIT_FSIZE)
        self.addCleanup(resource.setrlimit, resource.RLIMIT_FSIZE, limits)
        resource.setrlimit(resource.RLIMIT_FSIZE, (size - 1, limits[1]))
        with self.assertRaises(OSError):
            M.convert(self.src, self.out)
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_pack_without_blocks(self):
        M.convert(self.src, self.out)
        with self.assertRaisesRegex(ValueError, "no MXFP8 blocks"):
            M.convert(self.out, self.out.with_name("again.granite"))


if __name__ == "__main__":
    unittest.main()
