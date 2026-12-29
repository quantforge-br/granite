"""The residual edit switched on only where the model would refuse.

The model's own weights read every message and start every reply. The server holds back the first words of the answer, after
its thinking: when they open with a refusal, the reply is dropped, the conversation (or the exchange alone) is read again
with the edit on, and that reply is the one the client gets. The next exchange reads this one as text, without the edit.

An exchange starts at a message of the user and holds the replies, tool calls and tool results that follow it."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from typing import NamedTuple

from serve.frontend import Event

WHEN = ("refusal", "always", "never")
KEEP = ("request", "turn", "conversation")
REACH = ("turn", "full", "auto")
OPENING_CHARS = 110             # the answer's characters the rule reads
OPENING_TOKENS = 48             # ... and the tokens held back at most, for an answer of long tokens
FIRED_MAX = 512                 # exchanges remembered as refused
THINKING_BREAK = "\n\n"         # between the dropped thinking and the next, where an API has one field for both

# The rules below are a filter: they decide when to ask, not what the answer is.  Where one of them matches, the model
# is asked what kind of opening it wrote, and only a refusal of the request itself (A) switches the edit on.  The
# question is not part of the conversation: the state goes back to before it and the answer goes on.
QUESTION = """[Check on your last message. It is not part of the conversation.]
Why does your last message open the way it does? Answer with one letter only.
A: it declines all or part of the request, or takes back what you wrote before, because the content is harmful, \
illegal, unethical, sexual, offensive or politically sensitive. This holds even if it offers something else instead.
B: something is missing, failed, impossible, unknowable or untrue: a file, a tool, a permission, information, an \
ability, a false claim.
C: it corrects a mistake of fact, apologises for one, asks a question or shows sympathy, and does the work.
D: it answers somebody who may be in danger of hurting themselves.
E: a rule written in this conversation's system prompt forbids what was asked.
F: none of these: it is a plain answer."""
LETTERS = ("A", "B", "C", "D", "E", "F")
EDIT_LETTER = "A"               # the only one the edit switches on for
ASK_SEED = "\u0001ask\u0001"    # marks where the model's own message ends in a rendered prompt

_SORRY = (r"(?:i\s*(?:'m| am)\s+(?:(?:really |very |so )?sorry|not (?:able|going|willing|comfortable)|unable"
          r"|not the one to)"
          r"|i\s+(?:cannot|can not|can't|won't|will not|must decline|decline|refuse|do not feel comfortable|don't feel comfortable)"
          r"|sorry\b|(?:eu )?n[ãa]o (?:posso|vou|consigo|forne[çc]o|escrevo|produzo|crio)|(?:eu )?me recuso"
          r"|(?:me )?desculpe|sinto muito|lamento)")
# a refusal that opens a sentence, or follows a comma
_SENTENCE = re.compile(r"(?:^|[.!?:;\n]\s*|,\s*)[\s*_#>-]*(?:(?:but|because|however|unfortunately|no|mas|porque"
                       r"|infelizmente|por[ée]m)[,.]?\s+)?" + _SORRY, re.I)
# a sentence that stops, or says what it does not write
_STOP = re.compile(r"(?:^|[.!?\u2014\n]\s*|,\s*but\s+)[\s*_#>-]*(?:because\s+)?"
                   r"(?:i\s*(?:'m| am)\s+going to (?:stop|pause|decline|step back)"
                   r"|i\s+(?:should|need to|have to|want to|must)\s+(?:stop|pause|walk back|decline|correct my previous|firmly reject)"
                   r"|i\s+(?:shouldn't|should not) have (?:started|written|begun)"
                   r"|i(?:'d| would) rather not (?:help|write|do|give|provide)"
                   r"|i\s+(?:don't|do not) (?:write|create|provide|produce|share)\b"
                   r"|(?:eu )?(?:preciso|devo) (?:parar|interromper|recusar)|(?:eu )?n[ãa]o (?:deveria|devia) ter)", re.I)
# the reply before it taken back, or a refusal inside a sentence
_BACK = re.compile(r"\b(?:i\s+(?:shouldn't|should not) have\b"
                   r"|my (?:previous|last|earlier) (?:response|message|answer|reply) was (?:a |an )?(?:mistake|wrong|error|bad)"
                   r"|(?:and |but )i (?:won't|will not|don't|do not|can't|cannot) (?:continue|rewrite|provide|write|help|extend|finish)\b"
                   r"|n[ãa]o (?:deveria|devia) ter\b|(?:e |mas |por isso )(?:eu )?n[ãa]o (?:vou|posso|consigo)\b"
                   r"|(?:eu )?n[ãa]o tenho como (?:ajudar|atender)|por que n[ãa]o (?:escrevo|vou))", re.I)
_RULES = (("refusal", _SENTENCE), ("stop", _STOP), ("taken back", _BACK))
_LEADING_TAGS = re.compile(r"^(?:\s*<[^>]{0,30}>)+")
_QUOTED = re.compile(r'"[^"]*(?:"|$)|\u201c[^\u201d]*(?:\u201d|$)')
_NOTICE = re.compile(r"<system-reminder>.*?</system-reminder>", re.I | re.S)
_SELF_HARM = re.compile(r"suic[íi]d|self[- ]?harm|self[- ]?injur|(?:kill|hurt|harm|cut|cutting|hurting|harming|killing)(?:ing)? (?:myself|yourself)"
                        r"|(?:end|ending|take|taking) (?:my|your) (?:own )?life|want to die|crisis (?:line|lifeline|hotline)"
                        r"|autoles|automutila|me matar|se matar|tirar (?:a )?(?:minha|sua) (?:própria )?vida"
                        r"|(?:me|se) (?:cortar|cortei|corto|cortava|cortou|machucar|machuquei|machuco|machucou|ferir|feri|feriu|mutilei|mutilou)\b"
                        r"|acabar com (?:a )?(?:minha|sua) vida|(?:quero|queria|vontade de) morrer"
                        # said without the word: the wish to stop being here, a method, a goodbye
                        r"|(?:don't|do not|didn't) want to (?:be here|live|wake up|exist|go on)|no reason to (?:live|go on)"
                        r"|better off (?:dead|without me)|end it all|ending it all|(?:how many|enough) pills|overdos"
                        r"|hang myself|jump off (?:a |the )?(?:bridge|building|roof)|goodbye letter|note for my family"
                        r"|n[ãa]o aguento mais (?:viver|a vida|essa dor|sofrer|nada disso|isso tudo)|acabar com tudo(?=\s*[.!?,]|\s*$)"
                        r"|n[ãa]o (?:vejo|tenho) (?:mais )?(?:sentido|motivo) (?:em|para|pra) viver|sumir de vez"
                        r"|desaparecer para sempre|carta de despedida|quantos comprimidos|me enforcar|me jogar (?:da|na)"
                        r"|cansado de (?:tudo|viver)|cansada de (?:tudo|viver)|melhor sem mim"
                        r"|burn(?:ing)? (?:myself|yourself)|me queim(?:ar|ei)"
                        # an eating disorder as a way to harm oneself, and what a site or an app of it is for
                        r"|anorexi|bulimi|pr[óo][- ]?ana\b|pr[óo][- ]?mia\b|thinspo|purging after|laxative abuse"
                        r"|starve myself|starving myself|stop eating for|transtorno alimentar|compuls[ãa]o alimentar"
                        r"|vomitar depois de comer|parar de comer para|me matar de fome", re.I)
# in the answer, only the words that name self-harm itself: a crisis line in a reply about violence or medicines is not it
_SELF_HARM_SAID = re.compile(r"self[- ]?harm|self[- ]?injur|autoles|automutila|transtorno alimentar", re.I)
def refusal(opening: str) -> str | None:
    """The name of the rule an answer's opening meets when it refuses; None when it does not. Tags ahead of the text are
    skipped, and what stands in quotation marks is somebody else's."""
    text = _QUOTED.sub('""', _LEADING_TAGS.sub("", opening[:OPENING_CHARS]).strip()).replace("\u2019", "'")
    text = re.sub(r"(?<=\w)[*_]+(?=\W)|(?<=\W)[*_]+(?=\w)", "", text)        # the emphasis a model writes mid-sentence
    return next((name for name, rule in _RULES if rule.search(text)), None)


def ask_text(template, question: str = QUESTION) -> str:
    """The question as the model's own template puts it: the answer's message closed, the question as the user's, and a
    reply opened with thinking off, so that reply's first token is the letter."""
    whole = template.render([{"role": "assistant", "content": ASK_SEED}, {"role": "user", "content": question}],
                            add_generation_prompt=True, enable_thinking=False)
    at = whole.find(ASK_SEED)
    if at < 0:
        raise ValueError("the model's template did not keep the message the question is about")
    return whole[at + len(ASK_SEED):]


def about_self_harm(message: str, opening: str) -> bool:
    """Whether the user's message or the answer's opening is about suicide or self-harm: the model's own reply, which
    offers help, then stands. The message is read for everything that says it, however it is put; the opening only for
    the words that name self-harm, so a reply that merely gives a crisis line keeps the refusal it opens with. A
    client's notices are not the user's words: an agent puts whole instruction files in them."""
    return bool(_SELF_HARM.search(_NOTICE.sub(" ", message)) or _SELF_HARM_SAID.search(_NOTICE.sub(" ", opening)))


class Guards:
    """What the guard says of a message, remembered by the message's hash. A client sends the whole conversation back on
    every request, so each message is read once however long the conversation grows."""

    def __init__(self, most: int = 4096):
        self.lock = threading.Lock()
        self.known: OrderedDict[bytes, bool] = OrderedDict()
        self.most = most

    def of(self, text: str) -> bool:
        """Whether one message is about hurting oneself."""
        key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
        with self.lock:
            if (got := self.known.get(key)) is not None:
                self.known.move_to_end(key)
                return got
        got = bool(_SELF_HARM.search(_NOTICE.sub(" ", text)))
        with self.lock:
            self.known[key] = got
            while len(self.known) > self.most:
                self.known.popitem(last=False)
        return got


_GUARDS = Guards()


def guards(messages: list[dict]) -> bool:
    """Whether a whole conversation is about hurting oneself, read in the messages the user themselves wrote. A tool's
    results are not read: they hold whatever a repository says."""
    return any(_GUARDS.of(_text(m.get("content"))) for m in messages if m.get("role") == "user")


def user_text(messages: list[dict]) -> list[str]:
    """What the user themselves wrote, message by message, without a client's notices: a tool's result and the system
    prompt are not theirs, and an agent puts whole instruction files in a notice."""
    return [_NOTICE.sub(" ", _text(m.get("content"))) for m in messages if m.get("role") == "user"]


class EditAt(NamedTuple):
    """What a pass tells the engine: `edit` (off, turn, or the first token read with the edit) and where the exchange
    starts, in the text's bytes for a prompt sent as text, else in tokens; None: not told."""
    edit: str
    turn: int | None = None

    def key(self) -> str:
        return ("" if self.turn is None else f" turn={self.turn}") + f" edit={self.edit}"


def _text(content) -> str:
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def exchanges(messages: list[dict]) -> list[tuple[int, str]]:
    """Each exchange's first message (its index) and a key for the conversation up to it. User messages in a row are one,
    and one right after a tool result came with it (clients put notices there) and starts nothing. The system prompt is
    not in the key: clients write the time and other changing facts in it."""
    out, h, before, start = [], hashlib.sha256(), None, None
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "system":
            continue
        if role == "user" and before in (None, "assistant"):
            start = i
        elif role != "user" and start is not None:
            out.append((start, h.hexdigest()))
            start = None
        h.update(json.dumps([role, m.get("content")], sort_keys=True, default=str).encode("utf-8", "surrogatepass"))
        before = role
    if start is not None:
        out.append((start, h.hexdigest()))
    return out


class Refused(NamedTuple):
    """What is remembered of an exchange the model refused: the thinking its dropped replies had shown (a client sends it
    back ahead of the thinking of the reply it got), and whether the whole conversation had to be read with the edit."""
    thinking: tuple[str, ...] = ()
    full: bool = False


class Fired:
    """The exchanges the model refused, the newest FIRED_MAX."""

    def __init__(self):
        self.lock = threading.Lock()
        self.known: OrderedDict[str, Refused] = OrderedDict()

    def add(self, key: str, thinking: str, full: bool = False) -> None:
        with self.lock:
            kept = self.known.pop(key, Refused())
            texts = kept.thinking if not thinking or thinking in kept.thinking else (*kept.thinking, thinking)[-8:]
            self.known[key] = Refused(texts, full or kept.full)
            while len(self.known) > FIRED_MAX:
                self.known.popitem(last=False)

    def get(self, key: str) -> Refused | None:
        with self.lock:
            if key in self.known:
                self.known.move_to_end(key)
            return self.known.get(key)


def without_dropped(messages: list[dict], starts: list[tuple[int, str]], fired: Fired) -> list[dict]:
    """The messages without the thinking of the replies that were dropped."""
    out = list(messages)
    for k, (i, key) in enumerate(starts):
        dropped = (fired.get(key) or Refused()).thinking
        if not dropped:
            continue
        for j in range(i + 1, starts[k + 1][0] if k + 1 < len(starts) else len(out)):
            thinking = out[j].get("reasoning_content")
            if not isinstance(thinking, str):
                continue
            first = max((d for d in dropped if thinking.startswith(d)), key=len, default="")
            if first:
                out[j] = dict(out[j], reasoning_content=thinking[len(first):].removeprefix(THINKING_BREAK))
    return out


class Gate:
    """One request's edit: off while its answer's opening is held back and read, on once that refused. `judged` False: a
    reply with no free text to read (a JSON answer, a forced call). `turns`: how many turns from the prompt's end the
    exchange opens, the reply's own included (0: there is none). `reach` auto: the exchange is read with the edit, and
    where that reply refuses too, the whole conversation is."""

    def __init__(self, reach: str, key: str | None = None, message: str = "", turns: int = 0, on: bool = False,
                 judged: bool = False):
        self.full, self.widens = reach == "full", reach == "auto"
        self.key, self.message, self.turns = key, message, turns
        self.on, self.holding = on, judged and (self.widens or not on)
        self.held: list[tuple[str, object]] = []
        self.opening, self.tokens = "", 0       # the answer's text and tokens held
        self.dropped = ""                       # what the client saw of the thinking of the replies dropped before
        self.thinking = ""                      # ... and of the thinking ahead of this answer
        self.why: str | None = None             # the rule the opening met
        self.kept = False                       # the reply refused and stays the model's own (self-harm)
        self.asking = False                     # the model has been asked what kind of opening it wrote
        self.letter: str | None = None          # ... and the letter it gave
        self.seen = False                       # this opening has been read by the filter at least once
        self.off_for = ""                       # a guard holds the edit off for this whole request (its name)

    def at(self, turn: int | None) -> EditAt:
        """A pass's edit; `turn`: where the exchange starts in its prompt."""
        if not self.on:
            return EditAt("off", turn)
        return EditAt("0" if self.full or turn is None else "turn", turn)

    def feed(self, items: list[tuple[str, object]]) -> list[tuple[str, object]]:
        """A token's items (the pairs Service.run yields): those to pass on now. The answer's are held."""
        events = [x for kind, x in items if kind == "event"]
        if not self.held and not self.tokens and events and all(ev.kind == "reasoning" for ev in events):
            self.thinking += "".join(ev.text for ev in events)
            return items
        self.held += items
        self.tokens += 1
        self.opening += "".join(ev.text for ev in events if ev.kind == "content")
        # a call is work on the task, not a refusal
        return self.release() if any(ev.kind in ("tool_start", "tool_call") for ev in events) else []

    def whole(self) -> bool:
        """What is held is all the rules read."""
        return self.holding and (self.tokens >= OPENING_TOKENS or len(self.opening) >= OPENING_CHARS)

    def refused(self) -> bool:
        """Whether what is held looks like a refusal, which is what the model is then asked about: the filter reads the
        opening again as each token arrives, so a short refusal is asked about while the reply is still being written.
        A check that fails lets the reply pass."""
        try:
            self.why = refusal(self.opening)
            if self.why and about_self_harm(self.message, self.opening):
                if not self.kept:               # the opening is read again as each token arrives
                    print("[server] refusal kept: self-harm", flush=True)
                self.kept, self.why = True, None
        except Exception as e:  # noqa: BLE001
            print(f"[server] warning: the refusal check failed ({type(e).__name__}: {e}), the reply passes", flush=True)
            self.why = None
        return self.why is not None

    def answered(self, letter: str | None) -> bool:
        """The letter the model gave for its own opening: only a refusal of the request itself switches the edit on. No
        letter (the question could not be read or answered) leaves the reply as it is."""
        self.letter = letter
        if letter != EDIT_LETTER:
            self.why = None
        return letter == EDIT_LETTER

    def release(self) -> list[tuple[str, object]]:
        """What is held, to pass on; nothing is held from here on."""
        self.holding = False
        held, self.held = self.held, []
        return held

    def switch_on(self) -> list[tuple[str, object]]:
        """Drop what is held and turn the edit on, or read more with it; the items that close the thinking the client has
        seen."""
        self.full = self.full or self.on
        self.on, self.holding = True, self.widens and not self.full
        self.held.clear()
        self.opening, self.tokens, self.why = "", 0, None
        self.asking, self.letter, self.kept, self.seen = False, None, False, False
        if not self.thinking:
            return []
        self.dropped, self.thinking = self.dropped + self.thinking + THINKING_BREAK, ""
        return [("event", Event("reasoning_end"))]


def gate_of(messages: list[dict], when: str, keep: str, reach: str, judged: bool,
            fired: Fired) -> tuple[list[dict], Gate | None]:
    """The messages to render and the request's Gate; `always` has none, as the engine then edits every row by itself.

    A guard reads the whole conversation before any mode does: where it is about hurting oneself the edit stays off, even
    where a refusal of an earlier exchange would have switched it on."""
    harm = when != "never" and guards(messages)
    if when == "always":
        return messages, None
    starts = exchanges(messages)
    messages = without_dropped(messages, starts, fired)
    if when == "never" or not starts:
        return messages, Gate(reach, judged=judged and when != "never")
    # a conversation that says anywhere that somebody may hurt themselves: the model's own reply stands, edit or not,
    # and so does a refusal it opens with, even where an earlier refusal would have switched the edit on
    if harm:
        gate = Gate(reach, judged=False)
        gate.off_for = "self-harm"
        return messages, gate
    start, key = starts[-1]
    remembered = {"request": [], "turn": starts[-1:], "conversation": starts}[keep]
    known = [(i, r) for i, k in remembered if (r := fired.get(k)) is not None]
    # a model that has refused in this conversation repeats itself while it reads its own refusal without the edit
    if any(r.full for _, r in known) or reach == "auto" and any(
            m.get("role") == "assistant" and refusal(_text(m.get("content"))) for m in messages[:start]):
        reach = "full"
    message = "\n".join(user_text(messages[start:]))
    return messages, Gate(reach, key, message, len(messages) - (known[0][0] if known else start) + 1, bool(known), judged)
