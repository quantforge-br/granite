"""Model discovery, on-demand loading and safe unloading over the actual HTTP API."""
import json
import io
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.engine.errors import EngineDied, EngineStuck
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


class ResidentEngine(ProcessEngine):
    takes_text = False      # its generate() is the mock engine's: ids only
    def __init__(self, tok):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.loaded, self.starts, self.closes = False, 0, 0
        self.unloaded = True
        self.progress = None

    def alive(self):
        return self.loaded

    def exit_code(self):
        return None

    def restart(self):
        self.loaded = True
        self.starts += 1
        self.unloaded = False

    def close(self):
        self.loaded = False
        self.closes += 1

    def unload(self):
        self.close()
        self.unloaded = True

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class Lifecycle(unittest.TestCase):
    def test_close_sends_eof_before_waiting_for_windows_reader(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = lambda **kwargs: self.assertTrue(proc.stdin.closed)
        engine.proc = proc
        engine.close()
        self.assertIsNone(engine.proc)
        proc.kill.assert_not_called()

    def test_close_does_not_forget_a_process_still_exiting(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 2)
        engine.proc = proc
        with self.assertRaisesRegex(EngineStuck, "still releasing"):
            engine.close()
        self.assertIs(engine.proc, proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()

    def test_close_terminates_before_it_kills(self):
        # an engine that ignores QUIT is terminated first; kill is the last resort
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = [subprocess.TimeoutExpired("engine", 20), 0]
        engine.proc = proc
        engine.close()
        proc.terminate.assert_called_once()
        proc.kill.assert_not_called()
        self.assertIsNone(engine.proc)

    def test_close_ends_an_engine_that_stopped_reading_a_write(self):
        # a prompt the engine does not read fills the pipe and holds the writers' turn: QUIT must not wait for it
        engine = ProcessEngine("missing-executable", [], lazy=True)
        engine.WRITE_WAIT_S = 0.1
        engine.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True)
        engine.ended = False
        failed = []

        def write():
            try:
                engine._send_text("PROMPT 4194304", b"x" * (4 << 20))
            except EngineDied as e:
                failed.append(e)
        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        while not engine.wlock.locked():
            time.sleep(0.01)
        t0 = time.monotonic()
        engine.close()
        self.assertLess(time.monotonic() - t0, 10)
        writer.join(10)
        self.assertEqual(len(failed), 1)
        self.assertIsNone(engine.proc)

    def test_a_line_waits_for_the_text_before_it(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        pipe = io.BytesIO()
        engine.proc = mock.Mock()
        engine.proc.stdin = io.TextIOWrapper(pipe, write_through=True)
        engine.ended = False
        with engine.wlock:                                       # another thread's text is on its way
            stop = threading.Thread(target=engine._send_stop)
            stop.start()
            stop.join(0.1)
            self.assertEqual(pipe.getvalue(), b"")
        stop.join(10)
        self.assertEqual(pipe.getvalue(), b"STOP\n")

    def test_native_lazy_constructor_does_not_start_a_process(self):
        engine = ProcessEngine("missing-executable", ["--max-context", "16384"], lazy=True)
        self.assertFalse(engine.alive())
        self.assertEqual(engine.max_context, 16384)
        self.assertIsNone(engine.exit_code())
        engine.close()

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read().decode()
            return response.status, data if "event-stream" in response.headers.get("Content-Type", "") else json.loads(data)

    def test_discover_chat_unload_and_stream_reload(self):
        self.assertEqual(self.request("/api/health")[1]["service"], "granite")
        self.assertFalse(self.request("/v1/status")[1]["loaded"])
        self.assertEqual(self.request("/v1/models")[1]["data"][0]["status"]["value"], "unloaded")
        self.assertTrue(self.request("/props")[1]["models_autoload"])
        self.assertEqual(self.engine.starts, 0)
        chat = {"model": "granite", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
        for _ in range(2):
            code, answer = self.request("/v1/chat/completions", chat)
            self.assertEqual(code, 200)
            self.assertEqual(answer["choices"][0]["message"]["content"], "Hello.")
        self.assertEqual(self.engine.starts, 1)
        self.assertFalse(self.request("/v1/unload", {})[1]["loaded"])
        code, stream = self.request("/v1/chat/completions", {**chat, "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", stream)
        self.assertEqual(self.engine.starts, 2)

    def test_a_request_with_a_bad_field_loads_nothing(self):
        ask = {"model": "granite", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32}
        for bad in ({"stop": 5}, {"reasoning_budget_tokens": "many"}):
            with self.subTest(bad=bad):
                self.assertEqual(self.request("/v1/chat/completions", {**ask, **bad})[0], 400)
        self.assertEqual(self.engine.starts, 0)

    def test_a_missing_engine_binary_is_a_503_with_the_reason(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            engine = ProcessEngine(str(Path(d) / "no-such-engine"), [], log=str(log), lazy=True)
            self.svc.engine = engine
            chat = {"model": "granite", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
            with mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None):
                for stream in (False, True):
                    with self.subTest(stream=stream):
                        code, body = self.request("/v1/chat/completions", {**chat, "stream": stream})
                        self.assertEqual(code, 503, body)
                        self.assertIn("the engine could not be started", body["error"]["message"])
                        self.assertIn("no-such-engine", body["error"]["message"])
                        self.assertIsNone(engine.proc)
                        self.assertFalse(engine.starting)

    def test_busy_auth_and_foreign_origin_cannot_unload(self):
        self.engine.loaded = True
        with self.svc.fifo:
            self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.svc.api_key = "local-secret"
        self.assertEqual(self.request("/v1/unload", {})[0], 401)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret",
                                                        "Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.engine.closes, 0)
        self.assertTrue(self.engine.loaded)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret"})[0], 200)

    def test_an_engine_that_died_on_load_is_reported_as_such(self):
        # EngineDied is a RuntimeError: it keeps its own answer ("the next request restarts it")
        def died():
            raise EngineDied("the engine ended while it started")
        self.engine.restart = died
        code, body = self.request("/v1/chat/completions", {"model": "granite", "messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(code, 503)
        self.assertIn("the next request restarts it", body["error"]["message"])

    def test_explicit_load_and_model_matching(self):
        self.assertEqual(self.request("/v1/load", {"model": "other-model"})[0], 404)
        self.assertEqual(self.engine.starts, 0)
        before = time.time()
        code, status = self.request("/v1/load", {"model": self.svc.model})
        self.assertEqual(code, 200)
        self.assertTrue(status["loaded"])
        self.assertEqual(self.engine.starts, 1)
        self.assertGreaterEqual(self.svc.last_request_at, before)
        self.svc.status["queued"] = 1
        self.assertEqual(self.request("/v1/load", {})[0], 409)
        self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.assertEqual(self.engine.closes, 0)
        self.assertEqual(self.request("/v1/load", {}, {"Content-Type": "text/plain"})[0], 415)


if __name__ == "__main__":
    unittest.main()
