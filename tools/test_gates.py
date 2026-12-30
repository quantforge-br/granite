"""The flags with which the quality tools start the engine.

    python3 -m unittest tools.test_gates
"""
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


class GateFlags(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.engine = self.dir / "engine"   # keeps its flags and exits
        self.engine.write_text(f'#!/bin/sh\necho "$@" >> {self.dir}/flags\n')
        self.engine.chmod(0o755)
        for name in ("conv", "struct", "prose"):
            (self.dir / f"{name}.ids").write_text("1,2,3\n")
        (self.dir / "base.kld").write_bytes(b"_logits_" + struct.pack("<Iii", 4, 10, 1) + struct.pack("<4i", 1, 2, 3, 4))

    def tearDown(self):
        self.tmp.cleanup()

    def flags(self, tool: str, *args: str) -> list[str]:
        (self.dir / "flags").unlink(missing_ok=True)
        subprocess.run([sys.executable, str(TOOLS / tool), *args], capture_output=True, text=True, cwd=self.dir)
        return (self.dir / "flags").read_text().splitlines()[0].split()

    def test_the_engine_chooses_the_draft_window(self):
        # a window of more than one row is an error for a pack whose drafter is a file of its own
        greedy = ("greedy_identity.py", str(self.engine), str(self.engine), "--model", "m.granite", "--fixtures", str(self.dir))
        gate = ("ppl_gate.py", "--model", "m.granite", "--base", "base.kld", "--out", "out", "--engine-bin", str(self.engine))
        for tool, given in ((greedy, ("--", "--spec", "4")), (gate, ("--spec", "4"))):
            with self.subTest(tool[0]):
                self.assertIn("--max-context", self.flags(*tool))
                self.assertNotIn("--spec", self.flags(*tool))
                self.assertIn("--spec 4", " ".join(self.flags(*tool, *given)))


if __name__ == "__main__":
    unittest.main()
