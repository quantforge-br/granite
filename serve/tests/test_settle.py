"""What a finished request leaves: its history entry, the totals, the slot's last figures, its timings and the status."""
import contextlib
import io
import time
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import RunEnd, Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
LAST = {"prompt": 100, "prompt_read": 60, "reused": 40, "prompt_ms": 30.0, "decode_ms": 500.0, "generated": 50,
        "hits": 90, "lookups": 100, "offloaded": 100, "file_reads": 20, "drafts_offered": 40, "drafts_accepted": 30}


class Settle(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.engine.last = dict(LAST)

    def settle(self, st, par=False, **end):
        end = {"prompt_tokens": 100, "generated": 50, "finish": "stop", "cancelled": False, "thinking": False,
               "path": "/v1/messages", "last0": None, "before": None, "reused": None, "prompt_ms": None, "raw_ids": [], "edit": {},
               **end}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.svc.status_lock:
            timings = self.svc._settle(st, par, RunEnd(**end))
        return timings, out.getvalue()

    def running(self, **st):
        now = time.time()
        return {"busy": True, "started": now - 2.0, "first_token": now - 1.0, "passes": 1, "windows": 10,
                "window_tokens": 35, "slot": 0, "tail": "x", "tool": "t", **st}

    def test_a_finished_request(self):
        st = self.running()
        timings, line = self.settle(st)
        r = self.svc.history[-1]
        self.assertEqual({k: r[k] for k in r if k not in ("time", "duration_s")},
                         {"id": "r_0001", "path": "/v1/messages", "slot": 0, "finish": "stop", "prompt_tokens": 100,
                          "reused": 40, "output_tokens": 50, "prompt_ms": 30.0, "decode_tok_s": 100.0, "hit_rate": 0.9,
                          "pcie_share": 0.5, "ssd_share": 0.1, "drafts_offered": 40, "drafts_accepted": 30,
                          "ttft_s": 1.0, "draft_len": 3.5})
        self.assertEqual(self.svc.totals, {"prompt": 100, "reused": 40, "written": 50, "prompt_ms": 30.0,
                                           "decode_ms": 500.0})
        slot = dict(self.svc.slot_last[0])
        slot.pop("at")
        self.assertEqual(slot, {"ctx": 150, "offered": 40, "accepted": 30})
        self.assertEqual((timings["cache_n"], timings["predicted_n"]), (40, 50))
        self.assertEqual({k: v for k, v in self.svc.last_timings.items() if k != "at"}, timings)
        self.assertEqual((st["busy"], "tail" in st, "tool" in st), (False, False, False))
        self.assertEqual(line.count("\n"), 1)

    def test_the_first_run_gives_the_prompt_figures_and_every_pass_the_decode_figures(self):
        self.settle(self.running(passes=2, decode_ms=1000.0, decoded=80), reused=10, prompt_ms=70.0)
        r = self.svc.history[-1]
        self.assertEqual((r["reused"], r["prompt_ms"], r["decode_tok_s"]), (10, 70.0, 80.0))

    def test_without_a_done_line_the_figures_of_the_request_before_are_left_out(self):
        last = self.svc.engine.last
        timings, _ = self.settle(self.running(), finish="disconnect", generated=3, last0=last, before=last)
        r = self.svc.history[-1]
        self.assertIsNone(timings)
        self.assertIsNone(self.svc.last_timings)
        self.assertEqual((r["finish"], r["output_tokens"], r["reused"], r["prompt_ms"], r["decode_tok_s"]),
                         ("disconnect", 3, None, None, None))

    def test_the_status_shows_the_newest_request_still_running(self):
        first, second = self.running(slot=0, api="openai"), self.running(slot=1, api="anthropic")
        for st in (first, second):
            self.svc.live_reqs[id(st)] = (st, [])
        self.settle(second, par=True)
        self.assertEqual((self.svc.status["busy"], self.svc.status["api"]), (True, "openai"))
        self.settle(first, par=True)
        self.assertEqual((self.svc.status["busy"], self.svc.live_reqs), (False, {}))

    def test_a_request_that_never_ran_leaves_no_entry(self):
        timings, line = self.settle({"busy": False})
        self.assertEqual((timings, line, len(self.svc.history), self.svc.requests_done), (None, "", 0, 0))


if __name__ == "__main__":
    unittest.main()
