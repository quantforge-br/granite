"""muse_glimmer_vision.py on a tiny Muse Glimmer pack written without its vision tower: every old section kept byte for
byte, the new vision/mmproj the converter's own, and a wrong input refused without leaving an output."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "convert"))
import muse_glimmer_vision as mig  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from test_checkpoint_muse_glimmer import Fixture, convert  # noqa: E402


def without_vision(src: Path, out: Path) -> None:
    pack, w = ModelFile(str(src)), ModelWriter(str(out))
    for key in pack.names():
        if key != mig.SECTION:
            w.add_file(key, str(src), *pack.section(key))
    w.close()


class MigrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.ckpt = t / "ckpt"
        cls.ckpt.mkdir()
        Fixture(cls.ckpt)
        cls.full = t / "full.granite"
        r = convert(cls.ckpt, cls.full)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.old = t / "old.granite"
        without_vision(cls.full, cls.old)
        cls.new = t / "new.granite"
        mig.convert(cls.old, cls.ckpt, cls.new)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def out(self, name="out.granite") -> Path:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return Path(d.name) / name

    def test_old_sections_are_kept_and_the_vision_tower_added(self):
        old, new, full = ModelFile(str(self.old)), ModelFile(str(self.new)), ModelFile(str(self.full))
        self.assertNotIn(mig.SECTION, old.names())
        self.assertEqual(new.names(), full.names())
        for key in old.names():
            self.assertEqual(new.read(key), old.read(key), key)
            self.assertEqual(new.sections[key][2], old.sections[key][2], key)
        self.assertEqual(new.read(mig.SECTION), full.read(mig.SECTION))
        p = self.out("mmproj.gguf")
        p.write_bytes(new.read(mig.SECTION))
        kv = GGUFFile(p).metadata
        self.assertEqual((kv["general.architecture"], kv["clip.vision.projector_type"]), ("clip", "muse-glimmer-1.5"))

    def test_a_pack_with_a_vision_tower_is_refused(self):
        out = self.out()
        with self.assertRaisesRegex(ValueError, "already has vision/mmproj"):
            mig.convert(self.full, self.ckpt, out)
        self.assertFalse(out.exists())

    def test_another_release_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for p in self.ckpt.iterdir():
                (d / p.name).symlink_to(p)
            (d / "config.json").unlink()
            c = json.loads((self.ckpt / "config.json").read_text())
            c["text_config"]["sliding_window"] = 32
            (d / "config.json").write_text(json.dumps(c))
            out = self.out()
            with self.assertRaisesRegex(ValueError, "not the one"):
                mig.convert(self.old, d, out)
            self.assertFalse(out.exists())

    def test_a_damaged_pack_is_refused(self):
        bad = self.out("bad.granite")
        bad.write_bytes(self.old.read_bytes())
        off, _ = ModelFile(str(bad)).section("gguf")
        with bad.open("r+b") as f:
            f.seek(off + 5)
            b = f.read(1)
            f.seek(off + 5)
            f.write(bytes([b[0] ^ 1]))
        out = self.out()
        with self.assertRaisesRegex(ValueError, "invalid hash for gguf"):
            mig.convert(bad, self.ckpt, out)
        self.assertFalse(out.exists())

    def test_an_existing_output_is_kept(self):
        out = self.out()
        out.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            mig.convert(self.old, self.ckpt, out)
        self.assertEqual(out.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
