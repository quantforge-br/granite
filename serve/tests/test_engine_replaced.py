"""A request that outlives its engine process (a slow client, a wait for a slot) leaves the next process alone: it ends,
or starts over on that one with a slot of its own.

A scripted engine runs behind the real ProcessEngine; its tokens say which start of it made them."""
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine

FAKE = r'''import pathlib, queue, sys, threading
arg = lambda k: sys.argv[sys.argv.index(k) + 1]
slots, log = int(arg("--batch")), pathlib.Path(arg("--log-to"))
start = log.read_text().count("start\n") + 1 if log.exists() else 1
def note(text):
    with log.open("a") as f:
        f.write(text + "\n")
note("start")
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
say(f"INFO batch_slots={slots}" + (" slot0_solo=1" if "--in-slots" in sys.argv else ""))
say("READY 4096 stop")
def end(slot, finish):
    left, made = active.pop(slot)
    say(f"BDONE {slot} {made} {finish} 1.0")
solo = None
while True:
    try:
        line = lines.get(timeout=0.01 if active or solo else None)
    except queue.Empty:
        for slot in list(active):
            say(f"BT {slot} {start}")
            active[slot] = [active[slot][0] - 1, active[slot][1] + 1]
            if active[slot][0] <= 0:
                end(slot, "length")
        if solo:
            say(f"T {start}")
        continue
    word, *f = line.split()
    if word == "QUIT":
        break
    if word == "PMATCH":
        say(f"PMATCH {f[0]} " + " ".join(["0:0"] * slots))
    if word == "BSTOP":
        note(f"start {start}: {line}")
        if int(f[0]) in active:
            end(int(f[0]), "cancel")
    if word == "STOP" and solo:
        solo = None
        say("DONE 1 1 1 1 cancel")
    if word == "GEN":
        solo = line
    if word == "BGEN":
        say(f"T {start}")
        say("DONE 1 1 1 1 length")
        say(f"BADM {f[0]} 1")
        active[int(f[0])] = [int(f[1]) - 1, 1]
'''


class EngineReplaced(unittest.TestCase):
    def start(self, slots=2, *flags):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "engine.py", Path(tmp.name) / "log"
        script.write_text(FAKE, encoding="utf-8")
        real = subprocess.Popen
        patch = mock.patch.object(subprocess, "Popen",
                                  lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        self.engine = ProcessEngine("granite", ["--batch", str(slots), "--log-to", str(self.log), *flags])
        self.addCleanup(self.engine.close)

    def run_for(self, n=1000, prompt=(1, 2, 3)):
        return self.engine.generate(list(prompt), n, {}, threading.Event())

    @staticmethod
    def first(gen):
        return next(t for t in gen if t is not None)

    def in_slot(self, gen):
        """The run up to its first window: its admission is over, and the control lines are free. Its last token."""
        self.first(gen)
        return self.first(gen)

    def replace(self, slots=None):
        """The engine dies and the next request's restart() brings it back, maybe with other slots."""
        e = self.engine
        e.proc.kill()
        e.pump.join(10)
        if slots is not None:
            args = list(e.spawn[1])
            args[args.index("--batch") + 1] = str(slots)
            e.spawn = (e.spawn[0], args, *e.spawn[2:])
        e.restart()

    def rest(self, gen):
        """What a run still yields, and the error it ends with; within a few seconds."""
        got, raised = [], []

        def run():
            try:
                got.extend(t for t in gen if t is not None)
            except Exception as e:  # noqa: BLE001 - looked at by the test
                raised.append(e)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(8)
        self.assertFalse(t.is_alive(), "the request never ends")
        return got, raised[0] if raised else None

    def test_a_slow_client_reads_nothing_of_the_next_engine(self):
        self.start(2, "--in-slots")
        old = self.run_for()
        self.assertEqual(self.in_slot(old), 1)
        self.replace()
        new = self.run_for(200)
        self.assertEqual(self.in_slot(new), 2)                     # in the slot the first one had
        got, error = self.rest(old)
        self.assertIsInstance(error, EngineDied)
        self.assertEqual(set(got) - {1}, set())
        got, error = self.rest(new)
        self.assertIsNone(error)
        self.assertEqual(got, [2] * 198)
        self.assertEqual(self.engine.slot_busy, [False, False])

    def test_a_client_that_leaves_late_stops_nobody_else(self):
        self.start(2, "--in-slots")
        old = self.run_for()
        self.assertEqual(self.in_slot(old), 1)
        self.replace()
        new = self.run_for(200)
        self.assertEqual(self.in_slot(new), 2)
        slots = list(self.engine.slot_busy)
        old.close()
        self.assertEqual(self.engine.slot_busy, slots)
        self.assertEqual(self.rest(new), ([2] * 198, None))
        self.assertNotIn("start 2: BSTOP", self.log.read_text())

    def test_the_next_engine_has_fewer_slots(self):
        self.start(3, "--in-slots")
        runs = [self.run_for() for _ in range(3)]
        for run in runs:
            self.in_slot(run)
        self.replace(slots=2)
        runs[0].close()
        for run in runs[1:]:
            self.assertIsInstance(self.rest(run)[1], EngineDied)
        self.assertEqual(self.engine.slot_busy, [False, False])
        self.assertEqual(self.engine.slot_held, [0, 0])

    def test_a_slow_client_of_a_solo_run(self):
        self.start(2)
        old = self.run_for()
        self.assertEqual(self.first(old), 1)
        self.replace()
        got, error = self.rest(old)
        self.assertIsInstance(error, EngineDied)
        self.assertEqual(set(got) - {1}, set())
        self.assertEqual(self.first(self.run_for()), 2)          # the control lines are free again

    def test_a_slot_taken_before_the_restart_is_not_kept(self):
        self.start(2, "--in-slots")
        e = self.engine
        runs = [self.run_for(), self.run_for()]
        for run in runs:
            self.in_slot(run)
        waiter = self.run_for()
        got = []
        t = threading.Thread(target=lambda: got.append(self.first(waiter)), daemon=True)
        t.start()                                                # no slot is free: it waits for one
        self.wait_for(lambda: len(e.admission) == 1)
        self.assertTrue(e.ctl.acquire(timeout=5))
        runs[1].close()                                          # it takes this slot, and waits for the control lines
        self.wait_for(lambda: e.waiting == 1)
        self.replace()
        e.ctl.release()
        t.join(8)
        self.assertEqual(got, [2])
        self.assertEqual(sum(e.slot_busy), 1)                    # its slot is taken on the engine it runs on
        waiter.close()
        self.wait_for(lambda: not any(e.slot_busy))

    def test_waiting_for_a_slot_across_a_restart_without_any(self):
        self.start(2, "--in-slots")
        runs = [self.run_for(), self.run_for()]
        for run in runs:
            self.in_slot(run)
        waiter, ended = self.run_for(), []
        t = threading.Thread(target=lambda: ended.append(self.rest(waiter)[1]), daemon=True)
        t.start()
        self.wait_for(lambda: len(self.engine.admission) == 1)
        self.replace(slots=0)
        t.join(8)
        self.assertIsInstance((ended or [None])[0], EngineDied)

    def wait_for(self, what):
        deadline = time.monotonic() + 5
        while not what() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(what())


if __name__ == "__main__":
    unittest.main()
