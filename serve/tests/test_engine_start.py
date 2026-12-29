"""A start of the engine that fails, or that a shutdown overtakes, leaves no engine process behind.

A scripted engine runs behind the real ProcessEngine; each start of it adds a line to a file."""
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import process
from serve.engine.errors import EngineDied, EngineStartError
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]

FAKE = r'''import os, sys, time
mode, starts = sys.argv[-2:]
with open(starts, "a") as f:
    f.write("start\n")
if mode == "no-context":
    print("READY 0", flush=True)
if mode == "no-number":
    print("READY stop", flush=True)
if mode == "closed-output":
    os.close(1)
if mode == "slow":
    time.sleep(0.5)
    print("READY 4096 stop", flush=True)
    for line in sys.stdin:
        if line.startswith("QUIT"):
            sys.exit(0)
time.sleep(3600)
'''


class EngineStart(unittest.TestCase):
    def engine(self, mode):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.starts = Path(tmp.name) / "engine.py", Path(tmp.name) / "starts"
        script.write_text(FAKE, encoding="utf-8")
        real, self.procs = subprocess.Popen, []

        def popen(cmd, **kw):
            self.procs.append(real([sys.executable, str(script), *cmd[1:]], **kw))
            return self.procs[-1]
        patch = mock.patch.object(subprocess, "Popen", popen)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(lambda: [p.kill() for p in self.procs])
        quits = mock.patch.object(process, "QUIT_S", 1.0)
        quits.start()
        self.addCleanup(quits.stop)
        engine = process.ProcessEngine("granite", [mode, str(self.starts)], lazy=True)
        engine.RESTART_RETRY_S = 0.2
        return engine

    def test_a_failed_start_ends_the_process(self):
        for mode in ("no-context", "no-number", "closed-output"):
            with self.subTest(mode=mode):
                engine = self.engine(mode)
                engine.EXIT_WAIT_S = 0.2
                with self.assertRaises(EngineStartError):
                    engine.restart(tries=1)
                self.assertIsNotNone(self.procs[0].poll())       # the next start would find its VRAM taken
                self.assertTrue(self.procs[0].stdin.closed)
                self.assertTrue(self.procs[0].stdout.closed)

    def stopped_while_loading(self, mode):
        """Shutdown in the middle of a load: the load's error, once the engine is closed."""
        engine = self.engine(mode)
        svc = Service(engine, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        raised = []

        def load():
            try:
                svc.load()
            except Exception as e:  # noqa: BLE001 - looked at below
                raised.append(e)
        t = threading.Thread(target=load, daemon=True)
        t.start()
        deadline = time.monotonic() + 5
        while not self.starts.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        svc.stop()
        engine.close()
        t.join(10)
        self.assertFalse(t.is_alive())
        time.sleep(0.5)                                          # past the wait between two tries
        self.assertEqual(self.starts.read_text(), "start\n")
        self.assertIsNotNone(self.procs[0].poll())
        self.assertFalse(engine.alive())
        self.assertIsInstance(raised[0], EngineDied)

    def test_a_shutdown_ends_a_load_and_its_retries(self):
        self.stopped_while_loading("never-ready")

    def test_a_shutdown_as_the_engine_gets_ready(self):
        self.stopped_while_loading("slow")

    def test_nothing_starts_after_the_shutdown(self):
        engine = self.engine("slow")
        engine.stopping = True
        with self.assertRaises(EngineDied):
            engine.restart()
        self.assertEqual(self.procs, [])


if __name__ == "__main__":
    unittest.main()
