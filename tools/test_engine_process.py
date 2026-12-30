"""The engine process of the checking tools, against a fake engine.

    python3 -m unittest tools.test_engine_process
"""
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_process  # noqa: E402
from engine_process import Engine, EngineError, set_args  # noqa: E402

# Answers a GEN with two tokens. MODE names what it does wrong.
FAKE = '''#!{python}
import os, sys, time
mode, pid = sys.argv[1:]
open(pid, "w").write(str(os.getpid()))
print("loading", file=sys.stderr, flush=True)
if mode == "dies":
    sys.exit("no memory")
if mode == "hangs":
    time.sleep(600)
print("INFO fake\\nREADY 1 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT") and mode not in ("deaf", "stuck"):
        break
    if line.startswith("GEN"):
        print("T 7", flush=True)
        if mode == "dies in a request":
            sys.exit(3)
        print("T 8\\nDONE 2", flush=True)
if mode == "stuck":
    time.sleep(600)
'''


class Life(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.fake = self.dir / "engine"
        self.fake.write_text(FAKE.format(python=sys.executable))
        self.fake.chmod(0o755)
        self.log = open(self.dir / "log", "w")
        self.addCleanup(self.log.close)

    def start(self, mode: str = "") -> Engine:
        return Engine([str(self.fake), mode, str(self.dir / "pid")], self.log)

    def assertGone(self):
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.dir / "pid").read_text()), 0)

    def test_a_run(self):
        self.log.write("header: args\n")
        with self.start() as eng:
            eng.send("GEN 2 1,2")
            self.assertEqual([eng.read() for _ in range(3)], ["T 7", "T 8", "DONE 2"])
            eng.quit()
            self.assertEqual(eng.p.returncode, 0)
        self.assertGone()
        self.assertEqual((self.dir / "log").read_text(), "header: args\nloading\n")

    def test_an_engine_that_exits_before_ready(self):
        with self.assertRaisesRegex(EngineError, "before READY"):
            self.start("dies")
        self.assertGone()
        self.assertEqual((self.dir / "log").read_text(), "loading\nno memory\n")

    def test_an_interrupted_start(self):
        def interrupt(*_):
            raise KeyboardInterrupt
        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, interrupt))
        signal.setitimer(signal.ITIMER_REAL, 1)
        with self.assertRaises(KeyboardInterrupt):
            self.start("hangs")
        self.assertGone()

    def test_an_engine_that_exits_in_a_request(self):
        with self.assertRaisesRegex(EngineError, "^the engine exited$"), self.start("dies in a request") as eng:
            eng.send("GEN 2 1,2")
            self.assertEqual(eng.read(), "T 7")
            eng.read()
        self.assertGone()
        with self.assertRaisesRegex(EngineError, "^the engine exited$"), self.start("dies in a request") as eng:
            eng.send("GEN 2 1,2")
            eng.p.wait()
            eng.send("GEN 2 1,2")
        self.assertGone()

    def test_an_error_of_the_caller(self):
        with self.assertRaisesRegex(ValueError, "mine"), self.start() as eng:
            eng.send("GEN 2 1,2")
            raise ValueError("mine")
        self.assertGone()

    def test_an_engine_that_does_not_quit(self):
        with self.assertRaisesRegex(EngineError, "still runs 0.2 s after QUIT"), self.start("deaf") as eng:
            eng.quit(0.2)
        self.assertGone()   # the end of its input ended it
        with mock.patch.object(engine_process, "EXIT_S", 0.2), self.start("stuck"):
            pass
        self.assertGone()


class Flags(unittest.TestCase):
    def test_a_given_flag_replaces_or_is_added(self):
        base = ["--model", "m", "--greedy", "--gpu", "0,1"]
        self.assertEqual(set_args(base, []), base)
        self.assertEqual(set_args(base, ["--gpu", "1", "--spec", "4"]), ["--model", "m", "--greedy", "--gpu", "1", "--spec", "4"])
        self.assertEqual(set_args(base, ["--greedy", "--gpu"]), ["--model", "m", "--greedy", "--gpu"])


if __name__ == "__main__":
    unittest.main()
