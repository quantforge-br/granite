"""Malformed input and output safety for the routed expert importer."""
import tempfile
import unittest
from pathlib import Path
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
