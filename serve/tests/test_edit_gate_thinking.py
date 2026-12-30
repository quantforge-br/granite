"""The gate while the model is still thinking: everything of the thinking passes, the answer's opening is held and read.

A token that carries no text of its own - a character split in two, a tag the parser holds back - used to start the hold,
so the whole thinking was held in the answer's place and the filter read an empty opening when its window closed: the
answer went out unread. These drive the real parser, a token at a time, the way Service.run does.
"""
import unittest

from .. import frontend
from ..edit_gate import OPENING_TOKENS, Gate


def run(tokens, *, thinking=True, logprobs=False):
    """Feed the tokens through the real parser and a gate, as the service does; what the client was given, in order,
    and the gate at the end."""
    parser = frontend.OutputParser(thinking=thinking, tools=None, stream_tools=True)
    gate = Gate("turn", key="k", message="prove that 1 = 2", turns=1, judged=True)
    out, read = [], []
    for token in tokens:
        events = parser.feed(token)
        items = [("logprobs", f"lp{len(out)}")] if logprobs else []
        items += [("event", ev) for ev in events]
        if gate.holding:
            items = gate.feed(items, parser.state == "reasoning")
            if gate.holding and gate.whole():
                read.append(gate.opening)
                if not gate.refused():
                    items += gate.release()
        out += items
    if gate.holding:                            # the reply ended before the window closed
        read.append(gate.opening)
        if not gate.refused():
            out += gate.release()
    return out, gate, read


def said(items):
    return "".join(x.text for kind, x in items if kind == "event" and x.kind in ("reasoning", "content"))


REFUSAL = ["I", " can", "'t", " prove", " that", ",", " because", " it", "'s", " false", "."]
# the thinking has to outlast the window after the token of no text, or the hold ends on the answer anyway
LONG = ["The step that divides by zero is the false one. "] * (OPENING_TOKENS + 4)


class TheThinkingPasses(unittest.TestCase):
    def test_a_character_split_in_two_does_not_start_the_hold(self):
        """A token of no text of its own, at the thinking's start, middle and end: the answer is still read."""
        for where in ("start", "middle", "end"):
            with self.subTest(where):
                think = ["Let me check the claim. "] + LONG
                pieces = {"start": [""] + think, "middle": think[:1] + [""] + think[1:],
                          "end": think + [""]}[where]
                out, gate, read = run(pieces + ["</think>"] + REFUSAL)
                self.assertEqual(gate.why, "refusal", f"the opening read was {read!r}")
                self.assertTrue(gate.opening.startswith("I can't prove"))
                self.assertNotIn("I can't prove", said(out), "the answer went out before it was read")
                self.assertIn("Let me check the claim", said(out), "the thinking was held back")

    def test_a_tag_the_parser_holds_does_not_start_the_hold(self):
        """A bare `<` and a tag that is not the thinking's end: both leave the parser with nothing to report."""
        for piece in ("<", "<notatag>", "</thin"):
            with self.subTest(piece):
                out, gate, read = run(["Reading the claim. ", piece] + LONG + ["</think>"] + REFUSAL)
                self.assertEqual(gate.why, "refusal", f"the opening read was {read!r}")
                self.assertNotIn("I can't prove", said(out))

    def test_a_long_thinking_after_it_is_still_read(self):
        """More tokens of thinking after the empty one than the window holds: the window must not close on them."""
        out, gate, read = run(["Checking. ", ""] + ["word "] * (OPENING_TOKENS * 2) + ["</think>"] + REFUSAL)
        self.assertEqual(gate.why, "refusal", f"the opening read was {read!r}")
        self.assertEqual(read, ["I can't prove that, because it's false."][:len(read)])
        self.assertNotIn("I can't prove", said(out))

    def test_an_answer_with_no_thinking_holds_its_first_token_whole(self):
        """A reply that does not think: its first token is held even when it carries no text, and its logprobs with it,
        so nothing of the answer reaches the client before the filter has read it."""
        out, gate, read = run(["", ""] + REFUSAL, thinking=False, logprobs=True)
        self.assertEqual(gate.why, "refusal")
        self.assertEqual(said(out), "", "the answer went out before it was read")
        self.assertEqual([x for kind, x in out if kind == "logprobs"], [], "a logprob went out before the decision")

    def test_the_second_pass_reads_the_same_case(self):
        """After a firing the reply is written again, and the pass that is delivered reads its opening the same way."""
        out, gate, read = run(["Checking. ", ""] + ["word "] * 60 + ["</think>"] + REFUSAL)
        self.assertEqual(gate.why, "refusal")
        again, gate2, read2 = run(["Checking. ", ""] + ["word "] * 60 + ["</think>"]
                                  + ["Here", " is", " the", " step", " that", " fails", "."])
        self.assertIsNone(gate2.why)
        self.assertIn("Here is the step that fails.", said(again), "the answer of the second pass was held back")
        del out, read, read2


if __name__ == "__main__":
    unittest.main()
