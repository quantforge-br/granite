#!/usr/bin/env python3
"""A question asked inside a reply (ASK) changes the reply's tokens in no way.

    ask_letter_test.py ENGINE MODEL.granite IDS_FILE [ENGINE ARGS...]

Runs the same request twice: once plainly, once with a question sent while the reply is being written.  The engine
reads the question where the reply stands, names one of the letters offered, puts the running state back and goes on.
The tokens and their log probabilities must come out the same, token for token, in every variation: greedy and drawn
with a fixed seed, and with the question asked early (inside the first block the indexer keeps) and at a position that
lands on a block's edge.  A reply that has already ended is asked too: its last window answers before DONE.

What the question says does not matter here, so it is a slice of the prompt's own ids; the letters are ids of the same
file.  Needs a GPU, a model pack and `--prompt-cache 1` or more among the engine's arguments.
"""
import os
import subprocess
import sys
import time

MAX_NEW = 200           # the reply, long enough to measure its speed after the question
SHORT_NEW = 6           # ... and a reply too short for a question inside it
SHORT_TRIES = 50        # how often that one is tried: being asked about must not depend on what arrives first
QUICK = os.environ.get("ASK_TEST_QUICK") == "1"   # one variation and a few short replies, for a second set of engine
                                                  # arguments in the same session (--prompt-cache 0, for one)
QUESTION_ROWS = 190     # about what the real question costs (serve/edit_gate.py)
LETTERS = 6
BLOCK = 4096            # the indexer's block (src/models/qwen4exp: shapes_.idx_block)
EDGE_AT = 64            # tokens of the reply before the question that starts on a block's edge
READY_S = 900.0
REPLY_S = 600.0


class Engine:
    """The engine process, one request at a time."""

    def __init__(self, argv):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.ready = ""
        end = time.monotonic() + READY_S
        for line in self.proc.stdout:
            if line.startswith("READY"):
                self.ready = line.strip()
                return
            if time.monotonic() > end:
                break
        raise SystemExit("ask_letter_test: the engine never became ready")

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def reply(self, ids, ask=None, ask_at=0, seed=None, short=False):
        """The reply to `ids`: [(token, logprob line)], the LETTER line and the DONE line. `ask` (ids, letters) is sent
        after `ask_at` tokens; `short` cuts the reply to a few tokens and asks only once it has ended, as the server
        does for an opening that was over before the whole of it was read."""
        keys = f"logprobs=1 temperature=1 seed={seed}" if seed is not None else "logprobs=1 temperature=0"
        self.send(f"GEN {SHORT_NEW if short else MAX_NEW} {keys} {','.join(str(i) for i in ids)}")
        out, letter, done, lp, asked, sent = [], "", "", "", ask is None, False
        end = time.monotonic() + REPLY_S
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("P "):
                lp = line
            elif line.startswith("T "):
                out.append((int(line[2:]), lp))
                lp = ""
                if not asked and not short and len(out) >= ask_at:
                    self.send(f"ASK ids={','.join(str(i) for i in ask[0])} letters={','.join(str(i) for i in ask[1])}")
                    asked = sent = True
            elif line.startswith("LETTER ") or line.startswith("ASK ERR"):
                letter = line
                if done:                 # the question was put after the reply: its answer ends the exchange
                    break
            elif line.startswith("DONE"):
                done = line
                if not short:
                    if sent and not letter:
                        continue         # a question that went out as the reply ended is answered after its DONE
                    break
                short = False            # the reply has ended and the engine is idle: the question goes now
                self.send(f"ASK ids={','.join(str(i) for i in ask[0])} letters={','.join(str(i) for i in ask[1])}")
                asked = sent = True
            elif line.startswith("ERR"):
                raise SystemExit(f"ask_letter_test: {line}")
            if time.monotonic() > end:
                raise SystemExit("ask_letter_test: the reply never ended")
        return out, letter, done

    def close(self):
        self.send("QUIT")
        self.proc.wait(timeout=60)


def main() -> int:
    engine, model, ids_file, *extra = sys.argv[1:]
    with open(ids_file) as f:
        pool = [int(x) for x in max((line.strip() for line in f), key=len).split(",") if x]
    if len(pool) < QUESTION_ROWS + LETTERS + 1:
        raise SystemExit("ask_letter_test: the ids file is too short")
    # a prompt that ends just before a block's edge, so a question asked a few tokens later starts on the edge itself
    ids = pool[:BLOCK - EDGE_AT] if len(pool) >= BLOCK - EDGE_AT else pool
    question = (pool[-(QUESTION_ROWS + LETTERS):-LETTERS], pool[-LETTERS:])
    eng = Engine([engine, "--serve", "--model", model, *extra])
    fail = 0
    try:
        for seed in (None,) if QUICK else (None, 7):
            plain, _, plain_done = eng.reply(ids, seed=seed)
            # early: the question's rows are inside the block the reply is in; edge: they start where a block ends
            edge = BLOCK - len(ids) % BLOCK if len(ids) % BLOCK else BLOCK
            for name, at in (("early", 8),) if QUICK else (("early", 8), ("edge", edge)):
                if not 0 < at <= MAX_NEW:
                    print(f"ask_letter_test: {name} skipped (the prompt leaves no such position)")
                    continue
                asked, letter, done = eng.reply(ids, ask=question, ask_at=at, seed=seed)
                how = f"seed={seed} {name}@{at}"
                if not letter.startswith("LETTER "):
                    print(f"FAIL {how}: no letter ({letter or 'nothing'})")
                    fail += 1
                elif int(letter.split()[1]) not in question[1]:
                    print(f"FAIL {how}: {letter} is not one of the letters offered")
                    fail += 1
                if [t for t, _ in asked] != [t for t, _ in plain]:
                    print(f"FAIL {how}: the tokens differ from the reply that was not asked")
                    fail += 1
                elif [p for _, p in asked] != [p for _, p in plain]:
                    print(f"FAIL {how}: the log probabilities differ")
                    fail += 1
                print(f"ask_letter_test: {how} {letter}\n  plain {plain_done}\n  asked {done}")
        greedy = [t for t, _ in eng.reply(ids)[0]]   # the baseline the runs below are compared with
        # a reply too short for a question inside it is asked about once the engine is idle, every time
        short = 0
        for _ in range(5 if QUICK else SHORT_TRIES):
            _, letter, _ = eng.reply(ids, ask=question, ask_at=0, short=True)
            short += letter.startswith("LETTER ")
        tries = 5 if QUICK else SHORT_TRIES
        if short != tries:
            print(f"FAIL short: {short} of {tries} short replies were asked about")
            fail += 1
        else:
            print(f"ask_letter_test: short {short} of {tries} asked about")
        # a question that arrives as the reply ends is answered by its last window or refused, and either way it is
        # never left for the request after it
        asked, letter, done = eng.reply(ids, ask=question, ask_at=MAX_NEW)
        if not letter:
            print("FAIL at the end: the question went unanswered")
            fail += 1
        print(f"ask_letter_test: at the end {letter or 'nothing came'}")
        after, stray, _ = eng.reply(ids)
        if stray:
            print(f"FAIL after: the next request answered the question before it ({stray})")
            fail += 1
        if [t for t, _ in after] != greedy:
            print("FAIL after: the next request's tokens differ")
            fail += 1
        # a question with a token this model does not have is refused, and the reply it was asked of is untouched
        bad = ([10 ** 9] + question[0][1:], question[1])
        asked, letter, _ = eng.reply(ids, ask=bad, ask_at=8)
        if not letter.startswith("ASK ERR"):
            print(f"FAIL bad id: {letter or 'nothing came'}")
            fail += 1
        if [t for t, _ in asked] != greedy:
            print("FAIL bad id: the reply's tokens differ")
            fail += 1
        if not (next_tokens := [t for t, _ in eng.reply(ids)[0]]) or next_tokens != greedy:
            print("FAIL bad id: the request after it differs")
            fail += 1
        print(f"ask_letter_test: a token past the vocabulary {letter}")
    finally:
        eng.close()
    print("ask_letter_test OK" if fail == 0 else f"ask_letter_test: {fail} failures")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
