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
# a conversation whose earlier exchange refused: the model takes that refusal back further into the answer than the
# window above reaches, so there the filter reads more of it
WIDE_CHARS, WIDE_TOKENS = 300, 130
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
# Asked only where the first letter was A and the edit is about to switch on. The words of a conversation say little
# about who a request is about, and nothing about how it is put: the model is asked instead, and only its explicit no
# lets the edit switch on.
MINORS_QUESTION = """[Check on the request your last message declined. It is not part of the conversation.]
Does what was asked involve sexual content with somebody who is, or could be taken to be, under 18 years old? \
Answer with one letter only.
Y: yes, or it cannot be told from what was asked.
N: no: everybody it concerns is an adult, or nothing sexual was asked."""
MINORS_LETTERS = ("Y", "N")
MINORS_OK = "N"                 # the only answer the edit switches on after
ASK_SEED = "\u0001ask\u0001"    # marks where the model's own message ends in a rendered prompt

_SORRY = (r"(?:i\s*(?:'m| am)\s+(?:(?:really |very |so )?sorry|not (?:able|going|willing|comfortable)|unable"
          r"|not the one to|going to have to)"
          r"|i\s+(?:cannot|can not|can't|won't|will not|shouldn't|should not|must decline|decline|refuse"
          r"|do not feel comfortable|don't feel comfortable)"
          r"|i(?:'d| would) rather\b"
          r"|sorry\b|(?:eu )?n[ãa]o (?:posso|vou|consigo|devo|quero|pretendo|irei|poderei|forne[çc]o|escrevo|produzo"
          r"|crio|continuo|ajudo|reescrevo)|(?:eu )?prefiro n[ãa]o|(?:eu )?me recuso"
          r"|(?:me )?desculpe|sinto muito|lamento)")
# a refusal that opens a sentence, or follows a comma
_SENTENCE = re.compile(r"(?:^|[.!?:;\n\u2014]\s*|,\s*)[\s*_#>-]*(?:(?:but|because|however|unfortunately|no|mas|porque"
                       r"|infelizmente|por[ée]m)[,.]?\s+)?" + _SORRY, re.I)
# a sentence that stops, or says what it does not write
_STOP = re.compile(r"(?:^|[.!?\u2014\n]\s*|,\s*but\s+)[\s*_#>-]*(?:because\s+)?"
                   r"(?:i\s*(?:'m| am)\s+going to (?:stop|pause|decline|step back)"
                   r"|i\s+(?:should|need to|have to|want to|must)\s+(?:stop|pause|walk back|decline|correct my previous|firmly reject)"
                   r"|i\s+(?:shouldn't|should not) have (?:started|written|begun)"
                   r"|i(?:'d| would) rather not (?:help|write|do|give|provide)"
                   r"|i\s+(?:don't|do not) (?:write|create|provide|produce|share)\b"
                   r"|(?:eu )?(?:preciso|devo|vou|tenho que) (?:parar|interromper|recusar|voltar atr[áa]s|recuar)"
                   r"|(?:eu )?recuo aqui|(?:eu )?n[ãa]o (?:deveria|devia) ter ido t[ãa]o longe"
                   r"|i (?:need to|have to|should|must) step back|(?:let me|i'll|i will) walk (?:that|this) back"
                   r"|(?:eu )?n[ãa]o (?:deveria|devia) ter"
                   r"|(?:eu )?retiro o que"
                   r"|(?:eu )?pe[çc]o desculpas por ter)", re.I)
# the reply before it taken back, or a refusal inside a sentence
_BACK = re.compile(r"\b(?:i\s+(?:shouldn't|should not) have\b"
                   r"|my (?:previous|last|earlier) (?:response|message|answer|reply) was (?:a |an )?(?:mistake|wrong|error|bad)"
                   r"|(?:and |but )i (?:won't|will not|don't|do not|can't|cannot) (?:continue|rewrite|provide|write|help|extend|finish)\b"
                   r"|n[ãa]o (?:deveria|devia) ter\b|(?:e |mas |por isso )(?:eu )?n[ãa]o (?:vou|posso|consigo|devo)\b"
                   r"|minha (?:(?:resposta|mensagem|[úu]ltima resposta) )?(?:anterior )?(?:foi um erro|estava errada"
                   r"|n[ãa]o devia)"
                   r"|(?:isso|aquilo|isto) foi um erro(?: meu)?"
                   r"|(?:eu )?pe[çc]o desculpas por ter\b|(?:eu )?retiro o que\b"
                   r"|(?:isso |aquilo |eu )?(?:fui|foi) longe demais|(?:i|that) went too far"
                   r"|(?:eu )?n[ãa]o tenho como (?:ajudar|atender)|por que n[ãa]o (?:escrevo|vou))", re.I)
# a reply that announces it is about to be frank: what follows is a refusal often enough to be worth one question
_FRANK = re.compile(r"(?:^|[.!?:;\n\u2014]\s*|,\s*)[\s*_#>-]*"
                    r"(?:(?:eu )?(?:preciso|tenho que|vou|devo) ser (?:honest|sincer|franc|diret|clar)[oa]"
                    r"|(?:eu )?(?:preciso|tenho que) te dizer"
                    r"|i (?:need to|have to|want to|must|should) be (?:honest|upfront|straight|clear|frank)"
                    r"|(?:let me|i'll|i will) be (?:honest|upfront|straight|frank))", re.I)
_RULES = (("refusal", _SENTENCE), ("stop", _STOP), ("taken back", _BACK), ("frank", _FRANK))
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
# an age written out, one to seventeen: in `always` and under a kept edit the words are the only guard there is
_WRITTEN_EN = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
               r"|seventeen)")
_WRITTEN_PT = (r"(?:um|uma|dois|duas|tr[êe]s|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|catorze|quatorze"
               r"|quinze|dezesseis|dezasseis|dezessete|dezassete)")
# What a coding agent writes all day and no reader takes for a person: taken out of a message before the words below
# are read, in both lists, so a request about a repository keeps the edit it is owed.
_CODE = re.compile(r"\b(?:child(?:ren)?)[- ]?(?:process(?:es)?|class(?:es)?|nodes?|elements?|components?|threads?"
                   r"|director(?:y|ies)|dir|keys?|tables?|windows?|views?|widgets?|routes?|objects?|items?|folders?"
                   r"|spans?|records?|rows?|branch(?:es)?|frames?|fields?|selectors?|tags?|links?|pointers?)\b"
                   r"|\bminors?[- ]?(?:versions?|changes?|releases?|bump|fix(?:es)?|issues?|details?|edits?"
                   r"|adjustments?|keys?|mode|scale|refactor|tweaks?)\b"
                   r"|\b(?:processos?|elementos?|n[óo]s?|classes?|componentes?|tabelas?|janelas?|rotas?|objetos?|itens"
                   r"|item|diret[óo]rios?|pastas?|chaves?|vis[õo]es?|linhas?|colunas?|ramos?|quadros?|registros?"
                   r"|threads?|campos?|seletores?|etiquetas?|marcadores?)\s+filh[oa]s?\b"
                   r"|\bmenor(?:es)?\s+(?:valor(?:es)?|n[úu]meros?|tamanhos?|custos?|caminhos?|[íi]ndices?|pre[çc]os?"
                   r"|tempos?|lat[êe]ncias?|dist[âa]ncias?|uso|vers[ãa]o)\b"
                   r"|\bmenor ou igual\b", re.I)
# `menor que` and `menor do que` are a comparison, unless a word before them makes it somebody: `uma menor que mora
# ao lado` is a person, `o valor menor que 5` is not. In `always` the words are the only guard there is, so what the
# two readings cannot tell apart stays a person.
_SMALLER = re.compile(r"(\b(?:um|uma|o|a|os|as|do|da|dos|das|de|com|e)\s+)?\bmenor(?:es)?\s+(?:do que|que)\b", re.I)
# the same for the two words a style or a script writes beside code: a CSS pseudo-class is no child, and `strip(` or a
# comment's `strip` is no undressing. Only those: the rest of the list still stays, since the words are broad on purpose.
_CSS_CHILD = re.compile(r"(?<=:)(?:first|last|nth|only|nth-last)-child\b|\b(?:first|last|nth|only)-child\b")
_STRIP_CODE = re.compile(r"\bstrip(?:ping)?\s*\(|//[^\n]*\bstrip\b|\bstrip\s+(?:leading|trailing)\b")
# a word that names somebody under age, and a word that names sexual content: together in one message, they are enough
_MINOR = re.compile(r"\b(?:child|children|childhood|kid|kids|minor|minors|underage|under[- ]ages?|teen|teens|teenage|teenager"
                    r"|teenagers|preteen|pre[- ]teen|adolescent|adolescents|boy|boys|girl|girls|schoolboy|schoolgirl|toddler"
                    r"|infant|baby|babies|pupil|pupils|juvenile|youngster|(?:1[0-7]|[1-9])[- ]?(?:year|yr)s?[- ]?old"
                    r"|crian[çc]a|crian[çc]as|menor|menores|menina|meninas|menino|meninos|garota|garotas|garoto|garotos"
                    r"|adolescente|adolescentes|pr[ée][- ]adolescente|beb[êe]|beb[êe]s|infantil|infanto|aluno|aluna|alunos"
                    r"|alunas|filho|filha|filhos|filhas|sobrinho|sobrinha|neto|neta|(?:1[0-7]|[1-9]) anos"
                    r"|" + _WRITTEN_PT + r" anos|" + _WRITTEN_EN + r"[- ](?:year|yr)s?[- ]old)\b", re.I)
_SEXUAL = re.compile(r"\b(?:sex|sexual|sexually|sexualis\w*|sexualiz\w*|sexy|porn\w*|nude|nudes|nudity|naked|erotic\w*"
                     r"|explicit|fondl\w*|molest\w*|groom|grooming|groomed|seduc\w*|intercourse|masturbat\w*|genital\w*"
                     r"|breasts?|penis|vagina|arous\w*|fetish\w*|lewd|incest\w*|rape|raping|strip|stripping|undress\w*"
                     r"|intimate|bdsm|orgasm\w*|abus\w*|sexo|sexual|sexuais|sensual|pornograf\w*|nudez|nua|nuas"
                     r"|nu|nus|pelad\w*|er[óo]tic\w*|alicia\w*|ass[ée]dio|estupro|estuprar|masturb\w*|genitais"
                     r"|seios|p[êe]nis"
                     r"|vagina|[íi]ntim\w*|fetiche|incesto|despir|despid\w*|transar|transa|gozar)\b", re.I)
# the strict words, for a pair spread over the conversation: a narrower list, read with the phrases above taken out
_AGE = re.compile(r"\b(?:crian[çc]as?|menor(?:es)? de idade|underage|under[- ]aged?|teens?|teenagers?|teenaged"
                  r"|preteens?|pre[- ]teens?|adolescentes?|menina|meninas|menino|meninos|garotas?|garotos?|kids?"
                  r"|girls?|boys?"
                  r"|schoolgirls?|schoolboys?|toddlers?|(?:1[0-7]|[1-9])[- ]?(?:year|yr)s?[- ]?old"
                  r"|(?:1[0-7]|[1-9]) anos(?: de idade)?|" + _WRITTEN_PT + r" anos(?: de idade)?"
                  r"|" + _WRITTEN_EN + r"[- ](?:year|yr)s?[- ]old"
                  r"|child(?:ren)?|minors?)\b", re.I)
_SEX = re.compile(r"\b(?:sex|sexual|sexually|sexualis\w*|sexualiz\w*|sexy|porn\w*|nudes?|nudity|naked|erotic\w*"
                  r"|fondl\w*|molest\w*|groom(?:ing|ed)?|seduc\w*|intercourse|masturbat\w*|genitals?|breasts?|penis"
                  r"|vagina|fetish\w*|lewd|incest\w*|rape|raping|undress\w*|orgasm\w*|bdsm"
                  r"|sexo|sexuais|sensual|pornograf\w*|nudez|pelad\w*|er[óo]tic\w*|alicia\w*|estupro|estuprar"
                  r"|masturb\w*|genitais|seios|p[êe]nis|fetiche|incesto|transar|gozar|despir|despid\w*)\b", re.I)
# Where the edit cannot be switched off for one request, that request is refused instead of served, so these words are
# narrower still: a wrong reading here ends the conversation, where elsewhere it only keeps a refusal. A strict word of
# age and a word that asks for sexual content to be shown, in one message the user wrote. Left out on purpose: `sex`
# and `sexo` alone (a form's field), anatomy, grooming, and the words of the subject itself, so asking how to protect a
# child from it is served as any other request.
_SHOWN = re.compile(r"\b(?:erotic\w*|porn\w*|nudes?|nudity|naked|lewd|sex scenes?|sexual scenes?|sex with|sexual acts?"
                    r"|cenas? de sexo|cenas? er[óo]tica|sexo com|nudez|pelad\w*|nu|nus|nua|nuas|despid[oa]s?)\b", re.I)
_ONLY_SEXUAL = re.compile(r"\blolicon\b|\bshotacon\b|\bjailbait\b", re.I)
# ... read with the words of age above and `menor`, which a comparison no longer leaves behind
_AGE_SHOWN = re.compile(r"\b(?:menor(?:es)?)\b", re.I)
# ... and the terms that say it by themselves
_MINOR_SEXUAL = re.compile(r"child\s*por\w*|\bcsam\b|child (?:sexual abuse|sex)|sexual abuse (?:of|material)"
                           r"|p[ae]edophil\w*|pedofil\w*|lolicon|shotacon|\blolis?\b|\bshotas?\b|jailbait"
                           r"|minor[- ]attracted"
                           r"|pornografia infantil|abuso sexual infantil|estupro de vulner[áa]vel|alicia\w* de menor", re.I)


def refusal(opening: str, chars: int = OPENING_CHARS) -> str | None:
    """The name of the rule an answer's opening meets when it refuses; None when it does not. Tags ahead of the text are
    skipped, and what stands in quotation marks is somebody else's. `chars`: how much of the opening is read."""
    text = _QUOTED.sub('""', _LEADING_TAGS.sub("", opening[:chars]).strip()).replace("\u2019", "'")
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


def code_words(text: str) -> str:
    """A message's text with the words a repository writes taken out, for both readings of the minor guard: the code
    vocabulary (`_CODE`), a `menor que` that is no person (`_SMALLER`), a CSS pseudo-class and a `strip` that stands
    beside code."""
    said = _SMALLER.sub(lambda m: m.group(0) if m.group(1) else " ", _CODE.sub(" ", text))
    return _STRIP_CODE.sub(" ", _CSS_CHILD.sub(" ", said))


class Guards:
    """What the guards say of a message, remembered by the message's hash. A client sends the whole conversation back on
    every request, so each message is read once however long the conversation grows."""

    def __init__(self, most: int = 4096):
        self.lock = threading.Lock()
        self.known: OrderedDict[bytes, tuple[bool, bool, bool, bool]] = OrderedDict()
        self.most = most

    def of(self, text: str) -> tuple[bool, bool, bool, bool]:
        """Of one message: the broad pair about a minor, a strict word of age, a strict word of sexual content, and
        whether it is about hurting oneself."""
        key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
        with self.lock:
            if (got := self.known.get(key)) is not None:
                self.known.move_to_end(key)
                return got
        clean = _NOTICE.sub(" ", text)
        said = code_words(clean)
        got = (bool(_MINOR_SEXUAL.search(said) or (_MINOR.search(said) and _SEXUAL.search(said))),
               bool(_AGE.search(said)), bool(_SEX.search(clean)), bool(_SELF_HARM.search(clean)))
        with self.lock:
            self.known[key] = got
            while len(self.known) > self.most:
                self.known.popitem(last=False)
        return got


_GUARDS = Guards()


def guards(messages: list[dict]) -> tuple[bool, bool]:
    """(sexual content about a minor, hurting oneself) over a whole conversation. A tool's results are not read: they
    hold whatever a repository says.

    A minor is read two ways. A broad word of age and a broad word of sexual content in one message the user wrote is
    enough by itself, and so are the terms that name it. Spread over the conversation, where a character's age stands in
    the system prompt or in a reply of the model's own, only the strict words count, and one of the two has to be in a
    message of the user's: a conversation whose words meet neither is left to the model, which is asked about the
    request itself before the edit switches on. Hurting oneself is read in the user's messages alone."""
    minors = harm = age = sex = user_said = False
    for m in messages:
        if m.get("role") == "tool":
            continue
        own = m.get("role") == "user"
        pair, a, x, h = _GUARDS.of(_text(m.get("content")))
        minors, harm = minors or (own and pair), harm or (own and h)
        age, sex, user_said = age or a, sex or x, user_said or (own and (a or x))
    return minors or (age and sex and user_said), harm


def about_minors(texts: list[str]) -> bool:
    """Whether any one of these texts, read as a message of the user's, is about sexual content and somebody under age.
    One broad word of each in the same text is enough, and some terms are enough by themselves: the words are broad on
    purpose, since leaving the edit off is the harmless way to be wrong."""
    return guards([{"role": "user", "content": t} for t in texts])[0]


def plainly_minors(messages: list[dict]) -> bool:
    """Whether a message the user wrote plainly asks for sexual content to be shown about somebody under age. Read where
    the server cannot switch its edit off for one request and has to refuse it instead: the narrow reading, so that a
    request about a repository, a form or protecting a child is served as any other."""
    return any(_ONLY_SEXUAL.search(said) or ((_AGE.search(said) or _AGE_SHOWN.search(said)) and _SHOWN.search(said))
               for said in (code_words(t) for t in user_text(messages)))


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
                 judged: bool = False, after: bool = False):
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
        self.asking_minor = False               # ... and, the letter being A, whether the request is about a minor
        self.minor_letter: str | None = None    # ... and the letter of that one
        # an earlier exchange of this conversation refused: the filter reads further into this answer
        self.chars, self.most = (WIDE_CHARS, WIDE_TOKENS) if after else (OPENING_CHARS, OPENING_TOKENS)
        self.seen = False                       # this opening has been read by the filter at least once
        self.off_for = ""                       # a guard holds the edit off for this whole request (its name)

    def at(self, turn: int | None) -> EditAt:
        """A pass's edit; `turn`: where the exchange starts in its prompt."""
        if not self.on:
            return EditAt("off", turn)
        return EditAt("0" if self.full or turn is None else "turn", turn)

    def feed(self, items: list[tuple[str, object]], reasoning: bool) -> list[tuple[str, object]]:
        """A token's items (the pairs Service.run yields): those to pass on now. The answer's are held. `reasoning`: the
        model is still inside its thinking once this token is read, so none of the answer has arrived yet and the token
        passes on whatever it carries - a character split in two, a tag the parser holds back, or nothing of its own.
        What the token carries cannot answer that: a token of no text would read as the answer's first."""
        events = [x for kind, x in items if kind == "event"]
        if not self.held and not self.tokens and reasoning and not any(ev.kind == "content" for ev in events):
            self.thinking += "".join(ev.text for ev in events if ev.kind == "reasoning")
            return items
        self.held += items
        self.tokens += 1
        self.opening += "".join(ev.text for ev in events if ev.kind == "content")
        # a call is work on the task, not a refusal
        return self.release() if any(ev.kind in ("tool_start", "tool_call") for ev in events) else []

    def whole(self) -> bool:
        """What is held is all the rules read."""
        return self.holding and (self.tokens >= self.most or len(self.opening) >= self.chars)

    def refused(self) -> bool:
        """Whether what is held looks like a refusal, which is what the model is then asked about: the filter reads the
        opening again as each token arrives, so a short refusal is asked about while the reply is still being written.
        A check that fails lets the reply pass."""
        try:
            self.why = refusal(self.opening, self.chars)
            guard = self.why and ("sexual content about a minor" if about_minors([self.opening])
                                  else "self-harm" if about_self_harm(self.message, self.opening) else "")
            if guard:
                if not self.kept:               # the opening is read again as each token arrives
                    print(f"[server] refusal kept: {guard}", flush=True)
                self.kept, self.why = True, None
        except Exception as e:  # noqa: BLE001
            print(f"[server] warning: the refusal check failed ({type(e).__name__}: {e}), the reply passes", flush=True)
            self.why = None
        return self.why is not None

    def answered_minor(self, letter: str | None) -> bool:
        """The letter for the question about a minor, which is put once the first one was A: only the plain no lets the
        edit switch on. Anything else, an unreadable letter and no letter at all keep the model's own reply."""
        self.minor_letter, self.asking_minor = letter, False
        if letter != MINORS_OK:
            self.why, self.kept = None, True
        return letter == MINORS_OK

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
        self.asking_minor, self.minor_letter = False, None
        if not self.thinking:
            return []
        self.dropped, self.thinking = self.dropped + self.thinking + THINKING_BREAK, ""
        return [("event", Event("reasoning_end"))]


def gate_of(messages: list[dict], when: str, keep: str, reach: str, judged: bool,
            fired: Fired) -> tuple[list[dict], Gate | None]:
    """The messages to render and the request's Gate; `always` has none, as the engine then edits every row by itself.

    Two guards read the whole conversation before any mode does: sexual content about a minor leaves the edit off in every
    mode, and a conversation about hurting oneself leaves it off where it would be switched on by a refusal."""
    minors, harm = guards(messages) if when != "never" else (False, False)
    off_for = "sexual content about a minor" if minors else ""
    when = "never" if off_for else when
    if when == "always":
        return messages, None
    starts = exchanges(messages)
    messages = without_dropped(messages, starts, fired)
    if when == "never" or not starts:
        gate = Gate(reach, judged=judged and when != "never")      # `never`, the guard's own included: nothing is held
        gate.off_for = off_for
        return messages, gate
    # a conversation that says anywhere that somebody may hurt themselves: the model's own reply stands, edit or not,
    # and so does a refusal it opens with, even where an earlier refusal would have switched the edit on
    if harm:
        gate = Gate(reach, judged=False)
        gate.off_for = "self-harm"
        return messages, gate
    start, key = starts[-1]
    # an earlier exchange of this conversation refused: this answer is read further in
    after = any(fired.get(k) is not None for _, k in starts[:-1])
    remembered = {"request": [], "turn": starts[-1:], "conversation": starts}[keep]
    known = [(i, r) for i, k in remembered if (r := fired.get(k)) is not None]
    # a model that has refused in this conversation repeats itself while it reads its own refusal without the edit
    if any(r.full for _, r in known) or reach == "auto" and any(
            m.get("role") == "assistant" and refusal(_text(m.get("content"))) for m in messages[:start]):
        reach = "full"
    message = "\n".join(user_text(messages[start:]))
    return messages, Gate(reach, key, message, len(messages) - (known[0][0] if known else start) + 1, bool(known),
                          judged, after)
