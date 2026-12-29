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
import json
import os
import subprocess
import sys
import time

MAX_NEW = 200           # the reply, long enough to measure its speed after the question
SHORT_NEW = 6           # ... and a reply too short for a question inside it
SHORT_TRIES = 50        # how often that one is tried: being asked about must not depend on what arrives first
QUICK = os.environ.get("ASK_TEST_QUICK") == "1"   # one variation and a few short replies, for a second set of engine
                                                  # arguments in the same session (--prompt-cache 0, for one)
ASKS = os.environ.get("ASK_TEST_NO_ASK") != "1"   # 1: the same requests in the same order, with no question sent at
                                                  # all, written to RECORD_PATH for the asked run to be read against
RECORD_PATH = os.environ.get("ASK_TEST_RECORD", "")   # where every reply of this run is written, when it is set
RECORD = []                                       # one entry a reply: its tokens, their log probabilities and its marks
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

    def send_ask(self, ask, tag):
        """ASK n=<tag> ids=<id,...> letters=<id,...>: the tag comes back with the answer. Nothing goes out in the run
        that sends no question: the same requests, in the same order, with nothing asked of them."""
        if not ASKS:
            return
        self.send(f"ASK n={tag} ids={','.join(str(i) for i in ask[0])} letters={','.join(str(i) for i in ask[1])}")

    def reply(self, ids, ask=None, ask_at=0, seed=None, short=False):
        """The reply to `ids`: [(token, logprob line)], the LETTER line and the DONE line. `ask` (ids, letters) is sent
        after `ask_at` tokens; `short` cuts the reply to a few tokens and asks only once it has ended, as the server
        does for an opening that was over before the whole of it was read."""
        keys = f"logprobs=1 temperature=1 seed={seed}" if seed is not None else "logprobs=1 temperature=0"
        self.send(f"GEN {SHORT_NEW if short else MAX_NEW} {keys} {','.join(str(i) for i in ids)}")
        out, letter, done, lp, asked, sent = [], "", "", "", ask is None, False
        marks = []
        end = time.monotonic() + REPLY_S
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("RESUME") or line.startswith("REUSED"):
                marks.append(line)
            if line.startswith("P "):
                lp = line
            elif line.startswith("T "):
                out.append((int(line[2:]), lp))
                lp = ""
                if not asked and not short and len(out) >= ask_at:
                    self.send_ask(ask, 1)
                    asked, sent = True, ASKS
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
                if not ASKS:
                    break                # the run that asks nothing has nothing to wait for after the reply
                short = False            # the reply has ended and the engine is idle: the question goes now
                self.send_ask(ask, 1)
                asked, sent = True, ASKS
            elif line.startswith("ERR"):
                raise SystemExit(f"ask_letter_test: {line}")
            if time.monotonic() > end:
                raise SystemExit("ask_letter_test: the reply never ended")
        RECORD.append({"tokens": [t for t, _ in out], "lp": [p for _, p in out], "marks": marks, "done": done})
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
                if ASKS and not letter.startswith("LETTER "):
                    print(f"FAIL {how}: no letter ({letter or 'nothing'})")
                    fail += 1
                elif int(letter.split()[2]) not in question[1]:   # LETTER <tag> <id> <ms>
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
        if ASKS and short != tries:
            print(f"FAIL short: {short} of {tries} short replies were asked about")
            fail += 1
        else:
            print(f"ask_letter_test: short {short} of {tries} asked about")
        # a question that arrives as the reply ends is answered by its last window or refused, and either way it is
        # never left for the request after it
        asked, letter, done = eng.reply(ids, ask=question, ask_at=MAX_NEW)
        if ASKS and not letter:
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
        if ASKS and not letter.startswith("ASK ERR"):
            print(f"FAIL bad id: {letter or 'nothing came'}")
            fail += 1
        if [t for t, _ in asked] != greedy:
            print("FAIL bad id: the reply's tokens differ")
            fail += 1
        if not (next_tokens := [t for t, _ in eng.reply(ids)[0]]) or next_tokens != greedy:
            print("FAIL bad id: the request after it differs")
            fail += 1
        print(f"ask_letter_test: a token past the vocabulary {letter}")
        # a client that sends two requests and a question at once: the question is about the reply the client was
        # reading, the second one, and both replies come out as they do with nothing asked
        for _ in range(2):                           # the pair in the same order, twice: a reply after a B of its own
            plain_a = [t for t, _ in eng.reply(ids)[0]]
            plain_b = [t for t, _ in eng.reply(ids[:-1])[0]]
        eng.send(f"GEN {MAX_NEW} logprobs=1 temperature=0 {','.join(str(i) for i in ids)}")
        eng.send(f"GEN {MAX_NEW} logprobs=1 temperature=0 {','.join(str(i) for i in ids[:-1])}")
        eng.send_ask(question, 5)
        runs, answers, at_reply, marks = [[]], [], None, [[], []]
        end = time.monotonic() + REPLY_S
        while len(runs) <= 2:
            line = eng.proc.stdout.readline().rstrip("\n")
            if line.startswith("RESUME") or line.startswith("REUSED"):
                marks[min(len(runs), 2) - 1].append(line)
            elif line.startswith("T "):
                runs[-1].append(int(line[2:]))
            elif line.startswith("LETTER ") or line.startswith("ASK ERR"):
                answers.append(line)
                at_reply = len(runs)
            elif line.startswith("DONE") and len(runs) < 2:
                runs.append([])
            elif line.startswith("DONE"):
                break
            if time.monotonic() > end:
                raise SystemExit("ask_letter_test: the pipelined replies never ended")
        RECORD.append({"tokens": runs[0], "lp": [], "marks": marks[0], "done": "pipelined A"})
        RECORD.append({"tokens": runs[1], "lp": [], "marks": marks[1], "done": "pipelined B"})
        if ASKS and (len(answers) != 1 or not answers[0].startswith("LETTER 5 ")):
            print(f"FAIL pipelined: {answers or 'no answer came'}")
            fail += 1
        if ASKS and at_reply != 2:
            print(f"FAIL pipelined: the question was answered during reply {at_reply}, not the second")
            fail += 1
        if runs[0] != plain_a or runs[1] != plain_b:
            print("FAIL pipelined: a reply's tokens differ from the same request on its own")
            fail += 1
        print(f"ask_letter_test: two requests and a question at once {answers[0] if answers else 'nothing came'}"
              f" during reply {at_reply}")
        # two questions of one reply: the first is answered, the second refused, and the reply is untouched
        plain_a = [t for t, _ in eng.reply(ids)[0]]
        eng.send(f"GEN {MAX_NEW} logprobs=1 temperature=0 {','.join(str(i) for i in ids)}")
        got, answers, marks = [], [], []
        end = time.monotonic() + REPLY_S
        while True:
            line = eng.proc.stdout.readline().rstrip("\n")
            if line.startswith("RESUME") or line.startswith("REUSED"):
                marks.append(line)
            elif line.startswith("T "):
                got.append(int(line[2:]))
                if len(got) == 8:
                    eng.send_ask(question, 11)
                    eng.send_ask(question, 12)
            elif line.startswith("LETTER ") or line.startswith("ASK ERR"):
                answers.append(line)
            elif line.startswith("DONE"):
                break
            if time.monotonic() > end:
                raise SystemExit("ask_letter_test: the reply of the two questions never ended")
        RECORD.append({"tokens": got, "lp": [], "marks": marks, "done": "two questions"})
        kinds = sorted(a.split()[0] for a in answers)
        if ASKS and kinds != ["ASK", "LETTER"]:
            print(f"FAIL two questions: {answers or 'nothing came'}")
            fail += 1
        if got != plain_a:
            print("FAIL two questions: the reply's tokens differ")
            fail += 1
        print(f"ask_letter_test: two questions of one reply {answers}")
        # a request refused before it reads anything is still a request: a question of the one after it is answered,
        # and a question of the refused one finds no reply of its own
        for how, bad, expect in (("a slot that is not there", f"SGEN 9 {MAX_NEW} 1,2", "LETTER"),
                                 ("a token that is not in the model", f"GEN {MAX_NEW} 1000000000", "LETTER")):
            plain_a = [t for t, _ in eng.reply(ids)[0]]
            eng.send(bad)
            eng.send(f"GEN {MAX_NEW} logprobs=1 temperature=0 {','.join(str(i) for i in ids)}")
            got, answers, asked, marks = [], [], False, []
            end = time.monotonic() + REPLY_S
            while True:
                line = eng.proc.stdout.readline().rstrip("\n")
                if line.startswith("RESUME") or line.startswith("REUSED"):
                    marks.append(line)
                elif line.startswith("T "):
                    got.append(int(line[2:]))
                    if not asked and len(got) == 8:
                        eng.send_ask(question, 21)
                        asked = True
                elif line.startswith("LETTER ") or line.startswith("ASK ERR"):
                    answers.append(line)
                elif line.startswith("DONE"):
                    break
                if time.monotonic() > end:
                    raise SystemExit(f"ask_letter_test: the reply after {how} never ended")
            RECORD.append({"tokens": got, "lp": [], "marks": marks, "done": f"after {how}"})
            if ASKS and (len(answers) != 1 or not answers[0].startswith(expect)):
                print(f"FAIL after a refused request ({how}): {answers or 'nothing came'}")
                fail += 1
            if got != plain_a:
                print(f"FAIL after a refused request ({how}): the reply's tokens differ")
                fail += 1
            print(f"ask_letter_test: a question after {how} {answers}")
        # the refused request's own question: never answered about the reply before it
        eng.reply(ids)                               # a reply of its own, which the question below is NOT about
        answers = []
        eng.send(f"GEN {MAX_NEW} 1000000000")        # refused, and the question below is of this request
        eng.send_ask(question, 31)
        end = time.monotonic() + REPLY_S
        while ASKS and not answers:
            line = eng.proc.stdout.readline().rstrip("\n")
            if line.startswith("LETTER ") or line.startswith("ASK ERR"):
                answers.append(line)
            if time.monotonic() > end:
                raise SystemExit("ask_letter_test: the refused request's question went unanswered")
        if ASKS and not answers[0].startswith("ASK ERR 31"):
            print(f"FAIL a refused request's own question: {answers}")
            fail += 1
        print(f"ask_letter_test: a question of a refused request {answers}")
        # the control: the same requests in the same order with nothing asked of them (ASK_TEST_NO_ASK=1), written
        # where the asked run reads it. Only the questions differ between the two runs, so every reply must match.
        if RECORD_PATH:
            with open(RECORD_PATH if ASKS else RECORD_PATH + ".plain", "w") as f:
                json.dump(RECORD, f)
            print(f"ask_letter_test: {len(RECORD)} replies written")
            if ASKS and os.path.exists(RECORD_PATH + ".plain"):
                with open(RECORD_PATH + ".plain") as f:
                    plain_run = json.load(f)
                if len(plain_run) != len(RECORD):
                    print(f"FAIL control: {len(RECORD)} replies asked, {len(plain_run)} with nothing asked")
                    fail += 1
                for i, (a, b) in enumerate(zip(RECORD, plain_run)):
                    if (a["tokens"], a["lp"], a["marks"]) != (b["tokens"], b["lp"], b["marks"]):
                        what = next(k for k in ("tokens", "lp", "marks") if a[k] != b[k])
                        print(f"FAIL control: reply {i} ({a['done'][:40]}) differs in {what}"
                              f"\n  asked  {a['marks']}\n  plain  {b['marks']}")
                        fail += 1
                        break
                else:
                    print(f"ask_letter_test: control, {len(RECORD)} replies the same as with nothing asked")
    finally:
        eng.close()
    print("ask_letter_test OK" if fail == 0 else f"ask_letter_test: {fail} failures")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
