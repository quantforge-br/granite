"""With batch slots, an engine that stops answering is ended like a solo one, and a slow prompt read is not silence.

A scripted engine runs behind the real ProcessEngine. The prompt's first id picks what it does."""
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineSilent
from serve.engine.process import ProcessEngine

FAKE = r'''import queue, sys, threading, time
slots = int(sys.argv[sys.argv.index("--batch") + 1])
WINDOWS, HANG, NO_BSTOP, QUIET_READ, HUNG_READ, SLOW_READ, NO_PMATCH = range(1, 8)
lines, held, active = queue.Queue(), {}, {}
def say(text):
    print(text, flush=True)
def reader():
    for line in sys.stdin:
        line = line.strip()
        if line.startswith("PROMPTI "):
            held[len(held) + 1] = [int(x) for x in line.split()[1].split(",")]
            say(f"PROMPT {len(held)} {len(held[len(held)])}")
        else:
            lines.put(line)
    lines.put("QUIT")
threading.Thread(target=reader, daemon=True).start()
# slot 0 is the solo session: a lone request runs in a slot too
say(f"INFO batch_slots={slots} slot0_solo=1")
say("READY 4096 stop")
while True:
    try:
        line = lines.get(timeout=0.02 if active else None)
    except queue.Empty:
        for slot, does in list(active.items()):
            if does != HANG:
                say(f"BT {slot} 65")
        continue
    word, *f = line.split()
    if word == "QUIT":
        break
    if word == "PMATCH":
        if held[int(f[0])][0] == NO_PMATCH:
            time.sleep(3600)
        say(f"PMATCH {f[0]} " + " ".join(["0:0"] * slots))
    if word == "BSTOP" and active.get(int(f[0])) in (WINDOWS, QUIET_READ, SLOW_READ):
        del active[int(f[0])]
        say(f"BDONE {f[0]} 1 cancel 1.0")
    if word == "BSTOP" and active.get(int(f[0])) == NO_BSTOP:
        time.sleep(3600)
    if word == "BGEN":
        ids = held[int(f[-1][1:])]
        if ids[0] == QUIET_READ:                  # one chunk, as slow as its size allows
            time.sleep(1.5)
        if ids[0] == HUNG_READ:
            say(f"PP 1 {len(ids)} 1 1000.0")
            time.sleep(3600)
        if ids[0] == SLOW_READ:
            for k in range(1, 8):
                say(f"PP {k} {len(ids)} 1 1000.0")
                time.sleep(0.25)
        say("T 66")
        say(f"DONE 1 {len(ids)} 1 1 length")
        say(f"BADM {f[0]} 1")
        active[int(f[0])] = ids[0]
'''
WINDOWS, HANG, NO_BSTOP, QUIET_READ, HUNG_READ, SLOW_READ, NO_PMATCH = range(1, 8)


class BatchSilence(unittest.TestCase):
    SILENCE = 0.6

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "engine.py"
        script.write_text(FAKE, encoding="utf-8")
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("granite", ["--batch", "2"])
        self.engine.silence_s, self.engine.BDONE_WAIT_S = self.SILENCE, 0.1
        self.addCleanup(self.engine.close)
        self.addCleanup(self.engine.proc.kill)

    def run_for(self, ids, cancel=None):
        return self.engine.generate(ids, 1000, {}, cancel or threading.Event())

    def first(self, gen):
        """The run's tokens so far: its admission's one, read past the heartbeats."""
        return next(t for t in gen if t is not None)

    def within(self, seconds, fn):
        """`fn()` on a thread, which must be over in time; what it raised, or None."""
        raised = []

        def run():
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - looked at by the test
                raised.append(e)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(seconds)
        self.assertFalse(t.is_alive(), "the wait has no end")
        return raised[0] if raised else None

    def all_free(self):
        deadline = time.monotonic() + 5
        while (any(self.engine.slot_busy) or self.engine.ctl.locked()) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(self.engine.slot_busy, [False, False])
        self.assertFalse(self.engine.ctl.locked())

    def test_a_slot_whose_windows_stop_coming(self):
        gen = self.run_for([HANG, 2, 3])
        self.assertEqual(self.first(gen), 66)
        self.assertIsInstance(self.within(8, lambda: list(gen)), EngineSilent)
        self.assertFalse(self.engine.alive())                    # the next request restarts it
        self.all_free()

    def test_a_left_slot_that_never_ends(self):
        gen = self.run_for([NO_BSTOP, 2, 3])
        self.assertEqual(self.first(gen), 66)
        self.assertIsNone(self.within(8, gen.close))             # its BDONE is waited for in the background
        self.all_free()
        self.assertFalse(self.engine.alive())

    def test_a_prompt_read_that_hangs(self):
        self.assertIsInstance(self.within(8, lambda: list(self.run_for([HUNG_READ, 2, 3]))), EngineSilent)
        self.assertFalse(self.engine.alive())
        self.all_free()

    def test_a_left_prompt_read_that_hangs(self):
        gen = self.run_for([HUNG_READ, 2, 3])
        self.assertIsNone(next(gen))                             # its PP line
        self.assertIsNone(self.within(8, gen.close))
        self.assertFalse(self.engine.alive())                    # a late BADM would be the next request's
        self.all_free()

    def test_a_match_that_is_not_answered(self):
        self.assertIsInstance(self.within(8, lambda: list(self.run_for([NO_PMATCH, 2, 3]))), EngineSilent)
        self.assertFalse(self.engine.alive())
        self.all_free()

    def test_a_slow_prompt_read_holds_the_other_slots_up(self):
        for does, prompt in ((QUIET_READ, [QUIET_READ] + [7] * 99), (SLOW_READ, [SLOW_READ] + [7] * 9)):
            with self.subTest(does=does):
                leave = threading.Event()
                one = self.run_for([WINDOWS, 2, 3], leave)
                self.assertEqual(self.first(one), 66)
                got, failed = [], []

                def reads_on():
                    try:
                        got.extend(t for t in one if t is not None)
                    except Exception as e:  # noqa: BLE001 - looked at below
                        failed.append(e)
                reader = threading.Thread(target=reads_on, daemon=True)
                reader.start()
                other = self.run_for(prompt)
                self.assertEqual(self.first(other), 66)          # the read took longer than the silence allowed
                n = len(got)
                time.sleep(0.3)
                self.assertGreater(len(got), n)                  # the first request's windows went on after it
                self.assertEqual(failed, [])
                self.assertTrue(self.engine.alive())
                other.close()
                leave.set()
                reader.join(5)
                self.all_free()

    def test_a_left_prompt_read_goes_on_to_its_end(self):
        gen = self.run_for([SLOW_READ, 2, 3])
        self.assertIsNone(next(gen))
        gen.close()                                              # drained: each PP line gives the next its time
        self.assertTrue(self.engine.alive())
        self.all_free()
        self.assertEqual(self.first(self.run_for([WINDOWS, 2, 3])), 66)


if __name__ == "__main__":
    unittest.main()
