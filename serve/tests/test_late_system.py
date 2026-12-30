"""A system or developer message after the first turn keeps its role, and the model's template writes it as a system turn.
The template that takes a system message only first writes it as a user turn in its place, and the prompt before it is
unchanged."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.responses import input_messages  # noqa: E402
from serve.frontend import ChatTemplate, TemplateRequestError, anthropic_to_messages, as_sent, openai_to_messages  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.models.qwen import QwenTemplate  # noqa: E402

SOURCE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = QwenTemplate.from_file(SOURCE)
HISTORY = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
           {"role": "assistant", "content": "4"}]
LATE = {"role": "developer", "content": "Start every answer with OK."}
ASK = {"role": "user", "content": "3+3?"}
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}


class LateSystem(unittest.TestCase):
    def test_every_api_keeps_the_role(self):
        chat = openai_to_messages({"messages": HISTORY + [LATE, ASK]})[0]
        responses = input_messages({"instructions": "Be brief.", "input": [*HISTORY[1:], LATE, ASK]})
        messages = anthropic_to_messages({"system": "Be brief.", "messages": [*HISTORY[1:], {**LATE, "role": "system"}, ASK]})[0]
        for api, got in (("chat", chat), ("responses", responses), ("messages", messages)):
            with self.subTest(api=api):
                self.assertEqual([m["role"] for m in as_sent(got)], ["system", "user", "assistant", "system", "user"])
                self.assertEqual(got[3]["content"], LATE["content"])

    def test_one_that_holds_an_image_is_a_user_message(self):
        late = {"role": "developer", "content": [{"type": "text", "text": "The logo:"}, PICTURE]}
        messages = openai_to_messages({"messages": [*HISTORY, late, ASK]})[0]
        self.assertEqual([m["role"] for m in as_sent(messages)], ["system", "user", "assistant", "user", "user"])

    def test_the_models_templates_write_a_system_turn(self):
        jinja = lambda name: (FIXTURES / f"{name}_chat_template.jinja").read_text(encoding="utf-8")   # noqa: E731
        messages = as_sent(openai_to_messages({"messages": [*HISTORY, ASK, LATE]})[0])
        for architecture, source, opening in (
                ("qwen4exp", "", "<|im_start|>system\n"), ("nemotron_h", jinja("nemotron_h"), "<|im_start|>system\n"),
                ("mistral5", "", "[SYSTEM_PROMPT]"), ("muse_glimmer", jinja("muse_glimmer"), "<|start|>system<|message|>"),
                ("hy_v4_flash", jinja("hy_v4_flash"), "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>")):
            with self.subTest(architecture=architecture):
                prompt = dialect_for(architecture).template(source).render(messages)
                self.assertIn(opening + LATE["content"], prompt)
                self.assertLess(prompt.index(ASK["content"]), prompt.index(LATE["content"]))

    def test_mistral_has_a_user_turn_where_its_release_refuses_a_system_one(self):
        call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}
        late, more = {"role": "system", "content": "L1"}, {"role": "system", "content": "L2"}
        for before in ({"role": "assistant", "content": "4"}, {"role": "tool", "content": "r"}):
            history = [*HISTORY[:2], call, before] if before["role"] == "tool" else [*HISTORY[:2], before]
            prompt = dialect_for("mistral5").template("").render([*history, late, more, ASK])
            self.assertTrue(prompt.endswith("[INST]L1\n\nL2\n\n3+3?[/INST]"), prompt)

    def test_a_template_that_refuses_it_gets_a_user_turn_in_place(self):
        messages, tools, kw = openai_to_messages({"messages": HISTORY + [LATE, ASK]})
        messages = as_sent(messages)
        with self.assertRaises(TemplateRequestError):
            ChatTemplate.from_file(SOURCE).render(messages)
        before = TEMPLATE.render(openai_to_messages({"messages": HISTORY})[0], add_generation_prompt=False)
        prompt = TEMPLATE.render(messages, tools, **kw)
        self.assertTrue(prompt.startswith(before))
        self.assertIn("<|im_start|>user\nStart every answer with OK.<|im_end|>\n<|im_start|>user\n3+3?", prompt)


if __name__ == "__main__":
    unittest.main()
