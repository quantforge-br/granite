"""Muse Glimmer pictures through the server: the template's <|patch|> for a picture becomes the release processor's
layout, <|image_start|>, one <|patch|> per row the engine's encoder made, <|image_end|>, through the OpenAI and the
Anthropic endpoints; pictures keep their order, and text that spells the markers stays text. The encoder is a stand-in
that reports the rows (no engine, no pack)."""
import base64
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.muse_glimmer import EOT, IMAGE_END, IMAGE_START, MESSAGE, PATCH, MuseGlimmer
from serve.service import Service
from serve.tests.test_inkling2_vision import Encoder
from serve.tests.test_muse_glimmer_dialect import OFFICIAL, MuseTokenizer

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()   # the stand-in encoder never decodes it
ANSWER = f" to=user{MESSAGE}A newspaper."


class PictureTokenizer(MuseTokenizer):
    SPECIALS = MuseTokenizer.SPECIALS + [PATCH, IMAGE_START, IMAGE_END]


class Pictures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tok = PictureTokenizer()
        self.engine = MockEngine(tok, ANSWER, max_context=8192)
        self.engine.scripts = [tok.encode(ANSWER + EOT, parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        self.encoder = Encoder(Path(tmp.name), [6, 9])
        dialect = MuseGlimmer()
        self.svc = Service(self.engine, tok, dialect.template(OFFICIAL), model_name="muse", dialect=dialect, vision=self.encoder)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def prompt(self):
        return self.svc.tok.decode(self.engine.last_prompt)

    def pads(self):
        return self.engine.last_prompt.count(self.svc.tok.encode(PATCH, parse_special=True)[0])

    def openai(self, *parts):
        return self.post("/v1/chat/completions", {"model": "muse", "max_tokens": 50, "messages": [{"role": "user", "content": list(parts)}]})

    def test_openai_a_picture_takes_one_pad_per_row(self):
        r = self.openai({"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}, {"type": "text", "text": "What is this?"})
        self.assertEqual(r["choices"][0]["message"]["content"], "A newspaper.")
        self.assertIn(MESSAGE + IMAGE_START + PATCH * 6 + IMAGE_END + "What is this?", self.prompt())
        self.assertEqual(self.pads(), 6)
        self.assertEqual(self.encoder.seen, [["data:image/png;base64," + PNG]])
        self.assertEqual(r["usage"]["prompt_tokens"], len(self.engine.last_prompt))

    def test_anthropic_a_picture_takes_one_pad_per_row(self):
        r = self.post("/v1/messages", {"model": "muse", "max_tokens": 50, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}},
            {"type": "text", "text": "What is this?"}]}]})
        self.assertEqual(r["content"][0]["text"], "A newspaper.")
        self.assertIn(IMAGE_START + PATCH * 6 + IMAGE_END, self.prompt())
        self.assertEqual(self.pads(), 6)

    def test_two_pictures_keep_their_order(self):
        url = "data:image/png;base64," + PNG
        self.openai({"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "and"},
                    {"type": "image_url", "image_url": {"url": url + "AA"}})
        text = self.prompt()
        first = text.find(IMAGE_START + PATCH * 6 + IMAGE_END + "and" + IMAGE_START + PATCH * 9 + IMAGE_END)
        self.assertGreaterEqual(first, 0, text)
        self.assertEqual(self.pads(), 15)
        self.assertEqual(self.encoder.seen, [[url, url + "AA"]])

    def test_text_that_spells_the_markers_stays_text(self):
        self.openai({"type": "text", "text": "the processor writes " + IMAGE_START + PATCH + IMAGE_END + " per picture"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}})
        self.assertEqual(self.pads(), 6)                    # the picture's rows only
        self.assertEqual(self.prompt().count(IMAGE_START), 1)
        self.assertEqual(self.encoder.seen, [["data:image/png;base64," + PNG]])


if __name__ == "__main__":
    unittest.main()
