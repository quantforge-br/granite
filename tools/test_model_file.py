"""`model_file.py verify` checks every section of a .granite file against the SHA-256 in its table; `gguf_reader.py`
refuses a damaged GGUF header.

    python3 -m unittest tools.test_model_file
"""
import contextlib
import io
import resource
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ENTRY, HEADER, MAX_SECTIONS, ModelFile, ModelWriter, main  # noqa: E402


@contextlib.contextmanager
def full_disk(size: int):
    """No file grows past `size` bytes: the write that would fails, and so does each one after it."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def left_by_a_full_disk(convert, out: Path) -> list[str]:
    """What `convert`, which writes `out`, leaves beside it when the disk fills up at the start, midway and at the end."""
    convert()
    size = out.stat().st_size
    out.unlink()
    before, left = set(out.parent.iterdir()), set()
    for limit in (0, 4096, size // 2, size - 1):
        with full_disk(limit), contextlib.suppress(OSError):
            convert()
        left |= set(out.parent.iterdir()) - before
    return sorted(p.name for p in left)


class Verify(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.path = Path(self.td.name) / "tiny.granite"
        w = ModelWriter(str(self.path))
        w.add_bytes("meta", b'{"name": "tiny"}')
        w.add_bytes("dense", bytes(range(256)) * 64)
        w.close()

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(list(args))
        return rc, out.getvalue() + err.getvalue()

    def test_a_file_that_could_not_be_finished_is_discarded(self):
        path = self.path.with_name("other.granite")

        def write():
            w = ModelWriter(str(path))
            try:
                w.add_bytes("meta", bytes(5000))
                w.close()
            except OSError:
                w.discard()
                raise
        self.assertEqual(left_by_a_full_disk(write, path), [])
        write()
        self.assertTrue(ModelFile(str(path)).verify("meta"))

    def test_an_intact_file_passes(self):
        rc, text = self.run_main("verify", str(self.path))
        self.assertEqual(rc, 0, text)
        self.assertIn("2 sections, all match", text)

    def test_a_changed_byte_names_its_section(self):
        off, _ = ModelFile(str(self.path)).section("dense")
        with open(self.path, "r+b") as f:
            f.seek(off + 100)
            b = f.read(1)
            f.seek(off + 100)
            f.write(bytes([b[0] ^ 1]))
        rc, text = self.run_main("verify", str(self.path))
        self.assertEqual(rc, 1, text)
        self.assertIn("BAD dense", text)
        self.assertIn("ok  meta", text)

    def test_a_damaged_header_is_refused(self):
        whole = self.path.read_bytes()
        at = HEADER.size + ENTRY.size                                  # the second entry: a 64-byte name, then its offset
        for what, data in (("short", whole[:40]), ("no table", whole[:HEADER.size]),
                           ("sections", whole[:12] + (MAX_SECTIONS + 1).to_bytes(4, "little") + whole[16:]),
                           ("the same name twice", whole[:at] + whole[at - ENTRY.size:at - ENTRY.size + 64] + whole[at + 64:]),
                           ("past the end", whole[:at + 64] + b"\xff" * 8 + whole[at + 72:]),
                           ("in the header", whole[:at + 64] + bytes(8) + whole[at + 72:])):
            with self.subTest(what=what):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    ModelFile(str(self.path))
                self.assertEqual(self.run_main("verify", str(self.path))[0], 2)

    def test_a_file_that_is_not_granite_is_refused(self):
        other = Path(self.td.name) / "other.bin"
        other.write_bytes(b"\0" * 4096)
        rc, text = self.run_main("verify", str(other))
        self.assertEqual(rc, 2)
        self.assertIn("not a .granite model file", text)


class GgufHeader(unittest.TestCase):
    def read(self, data: bytes) -> GGUFFile:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tiny.gguf"
            path.write_bytes(data)
            return GGUFFile(path)

    @staticmethod
    def header(kind=4, value=struct.pack("<I", 64), n_dims=2) -> bytes:
        """One metadata value, general.alignment, and one F32 tensor of 4 x 2 values."""
        key, name = b"general.alignment", b"t"
        return (b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + struct.pack("<Q", len(key)) + key + struct.pack("<I", kind) + value +
                struct.pack("<Q", len(name)) + name + struct.pack("<I2QIQ", n_dims, 4, 2, 0, 0))

    def test_an_intact_header(self):
        g = self.read(self.header())
        self.assertEqual((g.alignment, g.data_start, g.tensors[0].shape), (64, 128, [4, 2]))

    def test_a_header_cut_anywhere_is_refused(self):
        whole = self.header()
        for size in range(len(whole)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "past the end"):
                self.read(whole[:size])

    def test_a_damaged_field_is_refused(self):
        text, array = 8, 9
        for what, data, why in (
                ("string length", self.header(text, struct.pack("<Q", 1 << 63)), "past the end"),
                ("array length", self.header(array, struct.pack("<IQ", 4, 1 << 61)), "past the end"),
                ("value type", self.header(13), "metadata type 13"),
                ("element type", self.header(array, struct.pack("<IQ", 13, 1)), "metadata type 13"),
                ("dimensions", self.header(n_dims=5), "5 dimensions"),
                ("alignment", self.header(value=struct.pack("<I", 65)), "general.alignment"),
                ("negative alignment", self.header(5, struct.pack("<i", -32)), "general.alignment"),
                ("alignment of another type", self.header(7, b"\1"), "general.alignment")):
            with self.subTest(what=what), self.assertRaisesRegex(ValueError, why):
                self.read(data)


if __name__ == "__main__":
    unittest.main()
