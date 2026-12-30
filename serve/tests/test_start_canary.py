"""The start-up canary: the first load records the hash of a fixed greedy read, a later load that reads the same
passes, and one that reads otherwise unloads the engine and fails the load with the reason."""
import tempfile
import unittest
from pathlib import Path

from serve import canary
from serve.api.logprobs import Token
from serve.engine.errors import EngineDied, EngineError, EngineStartError
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


def pick(tid, lp, alts):
    t = Token(tid)
    t.lp = (lp, alts)
    return t


class Engine(MockEngine):
    """Loads at once; its picks are `self.picks`."""

    def __init__(self, tok, binary):
        super().__init__(tok, "Hello.", max_context=4096)
        self.spawn = (str(binary), ["--model", "m.granite", "--gpu", "0,1"], None, None, None)
        self.up, self.unloaded, self.info, self.last = False, True, {}, {}
        self.finish, self.fails = "length", None
        self.picks, self.unloads, self.asked = [pick(5, -0.25, [(5, -0.25), (9, -1.5)])], 0, None

    def alive(self):
        return self.up

    def restart(self, tries=3):
        self.up, self.unloaded = True, False

    def unload(self):
        self.up, self.unloaded = False, True
        self.unloads += 1

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.asked = (list(ids), max_new, dict(sampling))
        yield from self.picks
        if self.fails is not None:
            raise self.fails
        self.last = {"finish": self.finish}


class StartCanary(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        (root / "granite").write_bytes(b"engine build one")
        tok = ByteTokenizer()
        self.engine = Engine(tok, root / "granite")
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.canary_file = root / "model" / "canary.json"

    def tearDown(self):
        self.dir.cleanup()

    def load_again(self):
        self.engine.unload()
        self.svc.ensure_loaded()

    def test_first_load_records_and_the_same_read_passes(self):
        self.svc.ensure_loaded()
        self.assertTrue(self.svc.canary_file.exists())
        ids, max_new, sampling = self.engine.asked
        self.assertEqual(ids, ByteTokenizer().encode(canary.TEXT, parse_special=False))
        self.assertEqual((max_new, sampling.get("temperature")), (canary.PICKS, 0.0))
        self.load_again()
        self.assertTrue(self.engine.alive())

    def test_a_changed_log_probability_unloads_and_fails(self):
        self.svc.ensure_loaded()
        self.engine.picks = [pick(5, -0.250001, [(5, -0.250001), (9, -1.5)])]
        with self.assertRaises(EngineStartError) as e:
            self.load_again()
        self.assertIn("start-up canary", str(e.exception))
        self.assertIn(str(self.svc.canary_file), str(e.exception))
        self.assertFalse(self.engine.alive())

    def test_a_read_that_a_shutdown_cut_short_records_nothing(self):
        self.engine.picks, self.engine.finish = [], "cancel"
        with self.assertRaises(EngineDied) as e:
            self.svc.ensure_loaded()
        self.assertIn("stopping", str(e.exception))
        self.assertFalse(self.svc.canary_file.exists())

    def test_a_read_the_engine_refuses_fails_the_load(self):
        self.engine.fails = EngineError("CUDA error 719")
        with self.assertRaises(EngineStartError) as e:
            self.svc.ensure_loaded()
        self.assertIn("CUDA error 719", str(e.exception))
        self.assertFalse(self.engine.alive())

    def test_a_hash_that_cannot_be_kept_fails_the_load(self):
        self.svc.canary_file.parent.write_text("a file where the folder goes")
        with self.assertRaises(EngineStartError) as e:
            self.svc.ensure_loaded()
        self.assertIn("start-up canary", str(e.exception))
        self.assertFalse(self.engine.alive())

    def test_another_binary_or_command_line_records_its_own(self):
        self.svc.ensure_loaded()
        Path(self.engine.spawn[0]).write_bytes(b"engine build two")
        self.engine.picks = [pick(7, -0.5, [(7, -0.5)])]
        self.load_again()
        self.engine.spawn = (self.engine.spawn[0], ["--model", "m.granite", "--gpu", "0"], None, None, None)
        self.engine.picks = [pick(8, -0.5, [(8, -0.5)])]
        self.load_again()
        self.assertTrue(self.engine.alive())
        self.assertEqual(len(__import__("json").loads(self.svc.canary_file.read_text())), 3)


if __name__ == "__main__":
    unittest.main()
