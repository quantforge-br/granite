import tempfile
import unittest
from pathlib import Path

from quality_rows import load, table

IDS = ["chat-0", "chat-1", "code-0"]
BASE = {(0, 1): (0.10, 1), (0, 2): (0.30, 0), (1, 1): (0.20, 1), (2, 1): (0.40, 1)}


class QualityRows(unittest.TestCase):
    def test_a_pack_by_category(self):
        lines = table(IDS, BASE, None)
        self.assertRegex(lines[1], r"^total +4 +3  0\.25000 .* 75\.00 ")
        self.assertRegex(lines[2], r"^chat +3 +2  0\.20000 .* 66\.67 ")
        self.assertRegex(lines[3], r"^code +1 +1  0\.40000 \[0\.40000, 0\.40000\]")

    def test_a_pair_is_the_candidate_minus_the_base(self):
        cand = {k: (kl - 0.05, 1) for k, (kl, _) in BASE.items()}
        self.assertRegex(table(IDS, BASE, cand)[1], r"^total +4 +3  -0\.05000 \[-0\.05000, -0\.05000\]  \+25\.00 ")

    def test_different_rows_are_refused(self):
        with self.assertRaisesRegex(ValueError, "different rows"):
            table(IDS, BASE, {k: v for k, v in BASE.items() if k != (2, 1)})

    def test_a_row_twice_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rows.tsv"
            path.write_text("0\t1\t0.1\t2.0\t1\n" * 2)
            with self.assertRaisesRegex(ValueError, "twice"):
                load(str(path))


if __name__ == "__main__":
    unittest.main()
