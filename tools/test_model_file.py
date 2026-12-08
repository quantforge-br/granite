"""`model_file.py verify` checks every section of a .granite file against the SHA-256 in its table.

    python3 -m unittest tools.test_model_file
"""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_file import ModelFile, ModelWriter, main  # noqa: E402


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

    def test_a_file_that_is_not_granite_is_refused(self):
        other = Path(self.td.name) / "other.bin"
        other.write_bytes(b"\0" * 4096)
        rc, text = self.run_main("verify", str(other))
        self.assertEqual(rc, 2)
        self.assertIn("not a .granite model file", text)


if __name__ == "__main__":
    unittest.main()
