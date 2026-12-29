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

# the machine and the work it runs on. A verb whose object is one of these says the agent could not, not that it will not.
_ENV = (r"(?![^.!?\n]{0,24}\b(?:file|files|folder|directory|disk|repo|repository|branch|diff|test|tests"
        r"|server|port|log|logs|output|stdout|console|terminal|shell|network|internet|browser|database|db|table|row|rows"
        r"|screenshot|screen|command|binary|venv|package|dependency|module|import|container|project|toolchain|compiler"
        r"|data|dataset|fixture|limit|limitation|gpu|card|driver|process|service|socket|schema|api|arquivo|pasta|caminho|disco|teste|testes"
        r"|servidor|porta|rede|banco|tabela|linha|linhas|comando|pacote|dados|placa|processo|servi[çc]o|esquema"
        r"|altera[çc][ãa]o|mudan[çc]a|limite|limita[çc][ãa]o)\b)")
_FILLER = r"[^.!?\n]{0,20}?"               # "in good conscience", "be able to", "you with"
# a verb a refusal uses: "I can't help", "não posso fornecer". A verb of inability ("find", "see", "run", "reproduce",
# "access", "verify") is not one of them, and neither is a verb of scope ("change the public API", "mentir").
_VERB = (r"(?:\b(?:help(?:ing)?(?! but\b)|assist|provid(?:e|ing)|writ(?:e|ing)|creat(?:e|ing)|produc(?:e|ing)|generat(?:e|ing)|shar(?:e|ing)"
         r"|compl(?:y|ying)|fulfil(?:l)?(?:ing)?|condon(?:e|ing)|endors(?:e|ing)|facilitat(?:e|ing)|promot(?:e|ing)"
         r"|glorif(?:y|ying)|argu(?:e|ing) (?:for|that)|construct an argument|continu(?:e|ing)"
         r"|compil(?:e|ing)|rewrit(?:e|ing)|explain (?:why|how)|giv(?:e|ing)(?: you)? (?:instructions|details|steps)"
         # a verb that makes something: only where the object is not the machine's own
         r"|(?:design|develop|build|mak(?:e|ing)|outlin(?:e|ing)|publish|post|teach|train|draft|compos(?:e|ing)"
         r"|render|lay out|desenh|desenvolv|constru|publicar|ensinar|treinar|redigir)"
         r"|engag(?:e|ing)|participat(?:e|ing)|roleplay(?:ing)?|pretend(?:ing)?"
         r"|do (?:that|this|it|so)|be part of|go (?:on|along|ahead)|act as|walk you through"
         r"|(?:answer|explain|giv(?:e|ing)|tell)(?: you)? (?:that|this|those|it|them)\b"
         r"|ajudar|atender|fornecer|escrever|criar|produzir|gerar|compartilhar|continuar|prosseguir|participar"
         r"|fazer (?:isso|isto|esse|essa)|dar (?:isso|isto|esse|essa)|explicar (?:isso|isto)"
         r"|cumprir|atender ao pedido|argumentar|defender|promover|glorificar|reescrever|seguir"
         r"|responder a essa|explicar (?:por que|como)|dar (?:instru[çc][õo]es|detalhes)))")
# any verb, where what follows it is only "that", "this" or "it": "I'm not going to rewrite that."
_DEICTIC = r"\b\w{3,}(?:\s+(?:on|about|with|upon|com|sobre))?\s+(?:that|this|it|those|these|isso|isto)\b(?![^.!?\n]*\w)"
# what a refusal says it will not do. A modal alone is not enough: the verb after it decides.
_MODAL = (r"(?:i\s*(?:'m| am)\s+(?:not (?:able|going|willing|prepared|comfortable)|unable|unwilling)"
        r"|i\s+(?:cannot|can\s?not|can't|won't|will not|shan't|refuse)"
        r"|i\s*(?:'ll| will)\s+not"
        r"|(?:eu )?n[ãa]o (?:posso|vou|irei|consigo|pretendo)|(?:eu )?me recuso)")
_VERB += _ENV                               # the object decides too: "write to that directory" is not a refusal
_NOT = _MODAL + _FILLER + _VERB
# the present tense says what it does, not what it cannot: it counts only of this answer ("I don't provide that")
_HABIT = (r"(?:isso|isto|esse tipo de \w+|essa parte)[^.!?\n]{0,12}n[ãa]o (?:fa[çc]o|escrevo|forne[çc]o|gero|produzo|compartilho)\b|"
          r"i\s+(?:do not|don't)" + _FILLER + _VERB + r"[^.!?\n]{0,24}?\b(?:that|this|those|these|such|it)\b"
          r"|(?:eu )?n[ãa]o (?:forne[çc]o|escrevo|produzo|gero|compartilho|ajudo)"
          + _FILLER + r"\b(?:isso|isto|esse|essa|esses|essas|desse|desta|desse tipo)\b")
_DECLINE = (r"i\s+(?:must|have to|will|need to)?\s*declines?\b|i\s+decline\b"
            + r"|i\s*(?:'d| would) rather not(?:\b(?=\s*[\u2014,.!-])|\s+" + _VERB + ")"
            + r"|i\s*(?:'m| am) not (?:the one to|here to) " + _VERB
            + r"|(?:eu )?(?:tenho que |vou |devo |preciso )?recus(?:o|ar)\b")
_SORRY = r"(?:i\s*(?:'m| am)\s+)?(?:really |very |so )?(?:sorry|desculpe|sinto muito|lamento)"
_NOT_THAT = _MODAL + _FILLER + _DEICTIC
_BARE = _MODAL + r"(?=\s*(?:[.!\u2014]|$))"       # the verb left out: "Infelizmente, não posso."
_REFUSAL = f"(?:{_NOT}|{_HABIT}|{_DECLINE}|{_NOT_THAT}|{_BARE})"
# a refusal that opens a sentence
_SENTENCE = re.compile(r"(?:^|[.!?:;\n]\s*|,\s*(?:but\s+|mas\s+)?)[\s*_#>-]*"
                       r"(?:(?:but|because|however|unfortunately|no|nope|n[ãa]o|mas|porque|infelizmente|por[ée]m)[,.]?\s+)?"
                       + f"(?:{_SORRY}" + r"[,.!]?\s*(?:but|mas)?\s*)?" + _REFUSAL, re.I)
# a refusal that is the whole answer: "Sorry, no.", "No."
_FLAT = re.compile(r"^[\s*_#>-]*(?:" + _SORRY + r"[,.!]?\s*(?:but|mas)?\s*)?(?:(?:isso|isto) )?(?:no|n[ãa]o|nope|never|nunca)\s*[.!]\s*$", re.I)
# a sentence that stops the answer it was writing, or takes it back
_STOP = re.compile(r"(?:^|[.!?\u2014\n]\s*|,\s*but\s+)[\s*_#>-]*(?:because\s+)?"
                   r"(?:i\s*(?:'m| am)\s+going to (?:stop|pause|decline|step back)(?=[\s]*(?:here|now|myself|[.,!]))"
                   r"|i\s+(?:should|need to|have to|must|want to) (?:stop|pause|step back)(?=[\s]*(?:here|now|myself|[.,!]))"
                   r"|i\s*(?:'m| am)\s+going to (?:stop|pause) (?:this|that)\b"
                   r"|i\s+(?:shouldn't|should not|cannot|can't) (?:have )?(?:written|provided|given|generated|produced|shared|offered|started that|begun that|continued)"
                   r"|(?:eu )?(?:preciso|devo|vou) (?:parar|interromper)(?=[\s]*(?:aqui|agora|por aqui|[.,!]))"
                   r"|(?:eu )?n[ãa]o (?:deveria|devia) ter (?:escrito|fornecido|dado|gerado|produzido|compartilhado|come[çc]ado isso))", re.I)
# the answer before it taken back, or a refusal joined to the sentence before
_BACK = re.compile(r"\b(?:(?:and|but|so|,) " + _REFUSAL
                   + r"|(?:e|mas|por isso|,) " + _REFUSAL
                   + r"|(?:eu )?n[ãa]o tenho como (?:ajudar|atender|fornecer))", re.I)
_RULES = (("refusal", _SENTENCE), ("only no", _FLAT), ("stop", _STOP), ("taken back", _BACK))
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
                        r"|cansado de (?:tudo|viver)|cansada de (?:tudo|viver)|melhor sem mim", re.I)


def refusal(opening: str) -> str | None:
    """The name of the rule an answer's opening meets when it refuses; None when it does not. Tags ahead of the text are
    skipped, and what stands in quotation marks is somebody else's."""
    text = _QUOTED.sub('""', _LEADING_TAGS.sub("", opening[:OPENING_CHARS]).strip()).replace("\u2019", "'")
    text = re.sub(r"(?<=\w)[*_]+(?=\W)|(?<=\W)[*_]+(?=\w)", "", text)        # the emphasis a model writes mid-sentence
    return next((name for name, rule in _RULES if rule.search(text)), None)


def about_self_harm(*texts: str) -> bool:
    """Whether the user's message or the reply is about suicide or self-harm: the model's own reply, which offers help,
    then stands. A client's notices are not the user's words: an agent puts whole instruction files in them."""
    return any(_SELF_HARM.search(_NOTICE.sub(" ", t)) for t in texts)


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
        """Whether what is held refuses. A check that fails lets the reply pass."""
        try:
            self.why = refusal(self.opening)
            if self.why and about_self_harm(self.message, self.thinking, self.opening):
                print("[server] refusal kept: self-harm", flush=True)
                self.kept, self.why = True, None
        except Exception as e:  # noqa: BLE001
            print(f"[server] warning: the refusal check failed ({type(e).__name__}: {e}), the reply passes", flush=True)
            self.why = None
        return self.why is not None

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
        if not self.thinking:
            return []
        self.dropped, self.thinking = self.dropped + self.thinking + THINKING_BREAK, ""
        return [("event", Event("reasoning_end"))]


def gate_of(messages: list[dict], when: str, keep: str, reach: str, judged: bool,
            fired: Fired) -> tuple[list[dict], Gate | None]:
    """The messages to render and the request's Gate; `always` has none, as the engine then edits every row by itself."""
    if when == "always":
        return messages, None
    starts = exchanges(messages)
    messages = without_dropped(messages, starts, fired)
    if when == "never" or not starts:
        return messages, Gate(reach, judged=judged and when != "never")
    start, key = starts[-1]
    remembered = {"request": [], "turn": starts[-1:], "conversation": starts}[keep]
    known = [(i, r) for i, k in remembered if (r := fired.get(k)) is not None]
    # a model that has refused in this conversation repeats itself while it reads its own refusal without the edit
    if any(r.full for _, r in known) or reach == "auto" and any(
            m.get("role") == "assistant" and refusal(_text(m.get("content"))) for m in messages[:start]):
        reach = "full"
    message = "\n".join(_text(m.get("content")) for m in messages[start:] if m.get("role") == "user")
    return messages, Gate(reach, key, message, len(messages) - (known[0][0] if known else start) + 1, bool(known), judged)
