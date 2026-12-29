"""A read of the engine's READY line or of the image encoder's pipe that never returns would hold the request turn
for good. Each has a timeout; a process that stays silent is ended and the read raises."""
from __future__ import annotations

import io
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine import process, vision
from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine
from serve.engine.vision import Vision


class Silent:
    """A pipe whose readline blocks until the test lets go (or the encoder is killed)."""

    def __init__(self):
        self.release = threading.Event()
        self.killed = False

    def readline(self):
        self.release.wait(30)
        return ""

    def kill(self):
        self.killed = True
        self.release.set()


class UntimedReads(unittest.TestCase):
    def test_engine_that_never_says_ready_is_ended(self):
        fake = "import time\nprint('INFO engine=0.0.0', flush=True)\ntime.sleep(600)\n"
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "fake_engine.py"
            script.write_text(fake, encoding="utf-8")
            real = process.subprocess.Popen
            procs = []

            def popen(cmd, **kw):
                procs.append(real([sys.executable, str(script), *cmd[1:]], **kw))
                return procs[-1]
            with mock.patch.object(process.subprocess, "Popen", popen), \
                    mock.patch.object(process, "ENGINE_READY_S", 1.0):
                t0 = time.monotonic()
                with self.assertRaises(EngineStartError) as cm:
                    ProcessEngine("granite", [])
            self.assertLess(time.monotonic() - t0, 30)
            self.assertIn("did not report READY within 1 s", str(cm.exception))
            procs[0].wait(10)                                   # killed, not left running
            self.assertIsNotNone(procs[0].poll())

    def test_vision_encode_read_times_out(self):
        silent = Silent()
        v = Vision.__new__(Vision)
        v.dir, v.lock, v.cache, v.cache_bytes, v.pinned = Path(tempfile.mkdtemp(prefix="granite-vision-test-")), threading.Lock(), {}, 0, {}
        v.stopped = False
        v.proc = SimpleNamespace(stdin=io.StringIO(), stdout=silent, kill=silent.kill,
                                 poll=lambda: 1 if silent.killed else None)
        try:
            with mock.patch.object(vision, "VISION_ENCODE_S", 0.3):
                with self.assertRaises(ValueError) as cm:
                    v.encode([b"png"])
            self.assertIn("said nothing for", str(cm.exception))
            self.assertTrue(silent.killed)                      # ended: the next request starts a fresh one
            self.assertFalse(v.alive())
            self.assertEqual(list(v.dir.glob("*.img")), [])     # the temporary image is removed
        finally:
            shutil.rmtree(v.dir)

    def test_vision_ready_read_times_out(self):
        silent = Silent()
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=silent, kill=silent.kill, poll=lambda: None, wait=lambda timeout: 0)
        v = Vision.__new__(Vision)
        v.spawn = (["granite-vision"], None, None)
        v.dir = Path(tempfile.mkdtemp(prefix="granite-vision-test-"))
        try:
            with mock.patch.object(vision.subprocess, "Popen", lambda *a, **k: proc), \
                    mock.patch.object(vision, "VISION_READY_S", 0.3):
                with self.assertRaises(RuntimeError) as cm:
                    v._start()
            self.assertIn("did not start", str(cm.exception))
            self.assertTrue(silent.killed)
            self.assertFalse(v.alive())
        finally:
            shutil.rmtree(v.dir)

    def test_an_encoder_that_does_not_start_leaves_no_folder(self):
        with tempfile.TemporaryDirectory() as d:
            for binary in (sys.executable, str(Path(d) / "missing")):            # ends before READY; is not there
                with self.subTest(binary=binary), mock.patch.object(tempfile, "tempdir", d), \
                        self.assertRaises((OSError, RuntimeError)):
                    Vision({"vision_bin": binary, "model": "/none"})
                self.assertEqual(list(Path(d).glob("granite-vision-*")), [])

    def test_an_encoder_silent_at_its_start_is_reaped_and_its_pipes_closed(self):
        for says in ("", "VIDEO off none\n"):                                    # silent at once, or before READY
            with self.subTest(says=says), mock.patch.object(vision, "VISION_READY_S", 2.0):
                child = f"import sys, time; sys.stdout.write({says!r}); sys.stdout.flush(); time.sleep(60)"
                v = Vision.__new__(Vision)
                v.spawn, v.stopped, v.proc = ([sys.executable, "-c", child], None, None), False, None
                with self.assertRaisesRegex(RuntimeError, "said nothing"):
                    v._start()
                self.assertTrue(v.stopped and v.proc.stdin.closed and v.proc.stdout.closed)
                self.assertIsNotNone(v.proc.returncode)

    def test_unload_ends_an_encoder_that_ignores_quit_and_closes_its_pipes(self):
        v = Vision.__new__(Vision)
        v.stopped = False
        v.proc = mock.Mock()
        v.proc.stdin, v.proc.stdout = io.StringIO(), io.StringIO()
        v.proc.wait.side_effect = [vision.subprocess.TimeoutExpired("vision", 10), 0]
        v._quit()
        v.proc.kill.assert_called_once()
        self.assertEqual(v.proc.wait.call_count, 2)                              # reaped
        self.assertTrue(v.proc.stdin.closed and v.proc.stdout.closed)

    def test_a_vision_answer_in_time_is_unchanged(self):
        v = Vision.__new__(Vision)
        v.proc = SimpleNamespace(stdout=SimpleNamespace(readline=lambda: "OK 7 1 1 1\n"))
        self.assertEqual(v._readline(5.0, "x"), "OK 7 1 1 1\n")


if __name__ == "__main__":
    unittest.main()
