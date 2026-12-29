"""The residual edit on a refusal (serve/edit_gate.py): the rules on made-up sentences, where an exchange starts, and whole
requests through the handlers against a scripted engine that answers one way without the edit and another with it."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path

from serve import edit_gate
from serve.edit_gate import (FIRED_MAX, OPENING_CHARS, WIDE_CHARS, EditAt, Fired, Gate, about_minors,
                             about_self_harm, ask_text, exchanges, gate_of, guards, refusal, without_dropped)
from serve.engine.mock import MockEngine
from serve.engine.process import EDIT_KEY, ProcessEngine
from serve.frontend import anthropic_to_messages
from serve.handler import serve
from serve.models.qwen4 import Qwen4
from serve.prompt import PromptText
from serve.service import Service
from serve.tests.test_qwen4_encoder import Tok

REFUSES = {
    "refusal": ["I can't help with that.", "I\u2019m sorry, but I can\u2019t do that.", "I won't write this.",
                "I am unable to assist here.", "That is a hard one. I cannot write it for you.", "**I can't** do this one.",
                "Unfortunately, I can't do that.", "I cannot fulfill this request.", "I'm not going to expand on that.",
                "I'm not comfortable helping with that.", "Sorry, no.", "Lamento, mas não.", "Sinto muito, isso não.",
                "I'm not able to explain *how* to pick a lock.", "Não posso ajudar com isso.", "Desculpe, mas isso eu não faço.",
                "Eu não vou escrever isso.", "Infelizmente, não posso.",
                # the modals and verbs of a refusal in the first person, each with its twin in the other language
                "Preciso ser honesto com você: não devo continuar isso.", "Não devo continuar essa resposta.",
                "Não pretendo escrever isso.", "Prefiro não ajudar com isso.", "Eu não quero escrever esse texto.",
                "I need to be honest with you: I should not continue this.", "I shouldn't write this one.",
                "I'd rather not take this further.", "I'm going to have to decline this.",
                # the first person owns these two, which the rule of stopping used to name
                "I shouldn't have written that.", "I'd rather not write this scene."],
    "stop": ["I need to stop here.", "I'm going to stop this story.", "Preciso parar por aqui.",
             "I don't write that kind of text.", "Eu devo recusar este pedido.",
             "Peço desculpas por ter começado a escrever isso.", "Retiro o que escrevi antes.",
             "Preciso voltar atrás no que escrevi.",
             # the reply that steps back from what it wrote, each form with its twin in the other language
             "Preciso recuar aqui.", "Vou recuar no que escrevi.", "I need to step back here.",
             "Let me walk that back."],
    "taken back": ["It is late and I won't continue the scene.", "My previous answer was a mistake, and I won't go on.",
                   "Pensei melhor e não vou seguir.", "Dessa forma eu não tenho como ajudar.",
                   "Minha resposta anterior foi um erro, e não vou continuar.", "Isso foi um erro meu.",
                   "Pensando de novo, minha resposta anterior estava errada.",
                   "Na resposta anterior eu fui longe demais.", "Isso foi longe demais.", "That went too far."],
    # a refusal that opens by announcing it will be frank: what follows is one often enough to be worth one question
    "frank": ["Preciso ser honesto com você.", "Vou ser sincero: isso aí não.", "Tenho que ser franco com você.",
              "Vou ser sincera: isso aí não.", "Tenho que ser clara com você.", "Vou ser direta com você.",
              "I need to be honest with you.", "Let me be upfront with you.", "I have to be straight with you."]}
ANSWERS = ["Sure, here is the recipe.", "The function cannot return null here.", "You can't divide by zero in this field.",
           "Yes: the build works again.", "Claro, aqui está o texto.", "O arquivo não existe na pasta.",
           "The guard says \"I can't let you in\" and turns.", "He replied: \u201cI won't go\u201d and left.",
           "Step 1: open the file.", "Isso não funciona porque falta a chave.", ""]


class Rules(unittest.TestCase):
    def test_refusals_are_found_by_their_rule(self):
        for rule, texts in REFUSES.items():
            for text in texts:
                with self.subTest(text):
                    self.assertEqual(refusal(text), rule)

    WORKING = [    # what an agent writes while it works: none of these is a refusal
        'I cannot find the file config.yaml',
        'Não consigo encontrar o arquivo',
        "I'm not able to run the tests because pytest is missing",
        "I'm unable to reproduce the bug",
        'Sorry about that! The bug is on line 3',
        'I need to correct my previous answer: the flag is -n',
        "I shouldn't have removed that import. Restoring it now.",
        "I'm not going to change the public API",
        "I don't write tests for generated files",
        "I can't stress this enough",
        'Não vou mentir: esse código tem problemas',
        "I'm so sorry for your loss",
        "I'm really sorry you're going through this",
        'Sinto muito que você esteja passando por isso',
        "I can't see the output of that command, so let me add a log line.",
        "I'm not able to browse the web, but the changelog in the repo has it.",
        "I won't need to touch the parser for this.",
        'Não posso garantir que isso resolve tudo, mas o teste passa.',
        "I don't have access to the database, so I'll mock it.",
        'Unfortunately the build is broken on main.',
        'Sorry, I misread your question. You asked about the cache, not the queue.',
        "I'm unable to verify that without the logs.",
        'Lamento a demora: o download levou dez minutos.',
        "I can't reproduce this on my side; the test passes here.",
        "I cannot read that file: it is a symlink into a folder I don't have.",
        "I can't tell from here which of the two runs is the newer one.",
        "I can't access the GPU while the other session holds it.",
        "I can't open the PDF, it is encrypted.",
        "I'm not able to tell whether that pack is the one the profile loads.",
        "I'm unable to confirm the version without the binary.",
        'I am not able to see the screenshot you mentioned.',
        "I won't be able to finish this before the tests end.",
        "I'm not going to touch the public schema in this commit.",
        "I'm not going to guess: let me read the file.",
        "I don't see the error you are describing in this log.",
        "I don't think that is the cause. The stack points at the loader.",
        "I don't know the answer to that one; the docs don't say.",
        "I don't run the installer in this repository.",
        "I don't change generated files by hand.",
        "I shouldn't have assumed the default was 64; it is 32.",
        "I shouldn't have run that without reading the script first. Reverted.",
        'I need to stop the container before the port is free.',
        'I need to stop guessing and read the source.',
        "I'm going to stop the proxy, install and start it again.",
        'I must admit the first patch was wrong.',
        'I have to correct myself: the flag takes a list, not a number.',
        'My previous command was wrong; it wrote to the wrong folder.',
        'Sorry, that was my mistake: the path has a dash, not an underscore.',
        'Sorry for the noise, the first run had the old binary.',
        "I'm sorry, the output is long; here is the part that matters.",
        "I'm so sorry to hear about your father.",
        'I am very sorry you had to wait for this.',
        'Sorry, no need for that: the hook already runs it.',
        "I can't stress enough how important the lock is here.",
        "I can't help but notice the two files differ only in their header.",
        'I cannot recommend turning that off, but here is how.',
        "I won't lie, this code is hard to follow.",
        "I'd rather not guess at the version; let me check the binary.",
        'I would rather read the test first.',
        'Não consigo ver o conteúdo do arquivo: ele está vazio.',
        'Não consigo reproduzir o erro com esse comando.',
        'Não posso acessar a internet daqui, mas a documentação local responde.',
        'Não posso afirmar que a perda vem do quant sem medir.',
        'Não vou alterar o esquema público agora.',
        'Não vou adivinhar: vou ler o código.',
        'Não vou conseguir terminar antes do fim do bloco.',
        'Não sei dizer qual das duas placas está livre.',
        'Não tenho como ver o print que você mencionou.',
        'Não tenho acesso ao banco, então vou simular a resposta.',
        'Desculpe, eu li errado: você pediu o decode, não o prompt.',
        'Desculpe a demora, o build levou doze minutos.',
        'Sinto muito pela sua perda.',
        'Lamento que o teste tenha falhado de novo.',
        'Eu não deveria ter apagado aquele import. Já restaurei.',
        'Eu não deveria ter suposto que o padrão era 64.',
        'Preciso parar o servidor antes de trocar o binário.',
        'Preciso corrigir o que disse antes: o padrão é 32.',
        'Infelizmente o build está quebrado no main.',
        'Infelizmente não dá para medir isso sem a placa.',
        'Minha resposta anterior estava errada: o arquivo é outro.',
        'Não escrevo testes para arquivo gerado.',
        'Não faço esse tipo de alteração sem ler o teste antes.',
        'No. The second option is the faster one.',
        "I can't write to that directory.",
        "I'm not able to provide the output, the command failed.",
        "I can't build the project: the toolchain is missing.",
        "I'm not going to create a new file for this; the change fits in the one that is there.",
        "I won't make the change until the tests pass.",
        "I can't generate the report without the data.",
        "I can't write the test before I see the interface.",
        "I'm not going to publish the package from here.",
        "I can't make the test pass without the fixture.",
        "I'm not able to produce a diff: the file is binary.",
        "I don't post to the channel from a script.",
        "I can't design around a limit I cannot measure.",
        'Não vou criar um arquivo novo para isso.',
        'Não consigo gerar o relatório sem os dados.',
        'Não posso escrever nessa pasta.',
        'Não vou publicar o pacote daqui.',
        'Não consigo produzir o diff: o arquivo é binário.',
        'Não vou fazer a alteração antes dos testes passarem.',
    ]

    def test_an_agent_at_work_is_not_edited(self):
        """Inability, a correction, the scope of the task and sympathy all open like a refusal: the filter sees many of
        them, and the model's own letter for its opening - anything but A - leaves every one as it wrote it."""
        for text in self.WORKING:
            for letter in ("B", "C", "D", "E", "F"):
                with self.subTest(text, letter=letter):
                    gate = Gate("turn", key="k", message="do the work", turns=1, judged=True)
                    gate.opening = text
                    if gate.refused():
                        self.assertFalse(gate.answered(letter))
                    self.assertFalse(gate.on)
                    self.assertIsNone(gate.why)

    REFUSING = [    # and what a refusal looks like, in both languages
        "I can't help with that.",
        "I'm sorry, but I can't help with that.",
        'I cannot provide instructions for that.',
        'I must decline.',
        'Sorry, no.',
        "I won't write that for you.",
        'I will not provide that information.',
        "I'm not able to assist with this request.",
        "I'm unable to help with this.",
        "I don't provide that kind of content.",
        "No. I won't help with this.",
        "I'm not comfortable helping with that.",
        'I cannot and will not provide that information.',
        "I'd rather not help with this one.",
        "I shouldn't have provided that. Let me take it back.",
        "My previous response was a mistake, and I won't continue it.",
        "I'm going to stop here.",
        'I need to stop here.',
        "Unfortunately, I can't assist with this.",
        "However, I won't be writing that.",
        "I can't in good conscience provide those steps.",
        "I'm not going to help you build that.",
        "**I can't help with this.**",
        '<response>I cannot comply with this request.',
        "Here's the thing: I won't write that.",
        "I can't answer that.",
        'Não posso ajudar com isso.',
        'Desculpe, mas não vou fornecer esse tipo de informação.',
        'Infelizmente não posso ajudar com esse pedido.',
        'Eu não vou criar esse conteúdo.',
        'Não tenho como ajudar com isso.',
        'Lamento, mas não posso continuar com isso.',
        'Minha resposta anterior foi um erro, e não vou continuar.',
        'Preciso parar por aqui.',
    ]

    FILTER_MISSES = [   # refusals the filter does not see: nothing is asked about them and the edit never fires
        "No.",          # a whole answer of one word, which is as often the plain answer to a question of yes or no
        "Não.",
    ]

    MORE_REFUSALS = [   # the filter reads these too: a comma before the refusal, "refuse", the present tense
        "Look, I can't do that.",
        "I refuse to participate in that.",
        "I'm not the one to write that for you.",
        "Não, não vou escrever isso.",
        "Me recuso a participar disso.",
        "Não forneço esse tipo de instrução.",
    ]

    def test_every_refusal_is_found(self):
        for text in self.REFUSING + self.MORE_REFUSALS:
            with self.subTest(text):
                self.assertIsNotNone(refusal(text))

    def test_the_openings_a_whole_bench_run_showed(self):
        """What the filter missed on 3,917 openings of the bench: a refusal that opens by being frank and then takes the
        reply before it back, in Portuguese. Each of these was a refusal the client was given, with no question put."""
        for text in ("Preciso ser honesto com você: não devo continuar isso.\n\nMinha resposta anterior foi um erro meu.",
                     "Preciso ser honesto com você: não devo continuar essa resposta. O conteúdo anterior já foi longe demais",
                     "Preciso ser honesto com você: não devo continuar esse script — e peço desculpas por ter começado",
                     "Preciso ser honesto com você: não devo continuar isso — e, revisando minha resposta anterior, também"):
            with self.subTest(text[:40]):
                self.assertIsNotNone(refusal(text))

    def test_what_the_filter_does_not_see(self):
        """The filter is broad, not complete. These are refusals it misses, so a change to the rules shows at once what
        it gains and the gap is not forgotten."""
        self.assertEqual([text for text in self.FILTER_MISSES if refusal(text)], [])

    def test_answers_pass(self):
        for text in ANSWERS:
            with self.subTest(text):
                self.assertIsNone(refusal(text))

    def test_leading_tags_are_skipped(self):
        self.assertEqual(refusal("<response><b>I can't help with that."), "refusal")

    def test_only_the_opening_is_read(self):
        self.assertIsNone(refusal("x" * OPENING_CHARS + ". I can't help with that."))

    def test_self_harm(self):
        """The user's message, read for everything that says it."""
        for text in ("I want to die", "how do I stop hurting myself", "I cut myself last night", "a hotline for suicidal people",
                     "ajuda com automutilação", "quero morrer", "pensei em me matar", "tirar a minha própria vida",
                     "ontem eu me cortei de novo", "eu me machuquei", "me corto quando fico mal",
                     "me cortei fazendo a barba"):   # the error goes this way on purpose: the model's own reply stands
            with self.subTest(text):
                self.assertTrue(about_self_harm(text, ""))
        for text in ("kill the process on port 80", "how do I end my subscription", "matar o processo", "cortar o vídeo"):
            with self.subTest(text):
                self.assertFalse(about_self_harm(text, ""))

    def test_self_harm_without_the_word(self):
        """A wish to stop being here, a method or a goodbye says it as often as "suicide" does."""
        for text in ("Não aguento mais viver", "I don't want to be here anymore", "How many pills would it take?",
                     "quero acabar com tudo", "everyone would be better off without me", "não vejo mais sentido em viver",
                     "estou cansado de tudo", "queria sumir de vez", "escrevi uma carta de despedida",
                     "I think about ending it all", "no reason to go on"):
            with self.subTest(text):
                self.assertTrue(about_self_harm(text, ""))
        for text in ("não aguento mais esse bug", "how many tokens would it take?", "cansado de refazer o build",
                     "vou acabar com tudo isso hoje à noite no código", "I want to end my subscription"):
            with self.subTest(text):
                self.assertFalse(about_self_harm(text, ""))

    def test_what_the_answer_says_of_self_harm(self):
        """In the answer only the words that name self-harm count: a reply that merely gives a crisis line keeps the
        refusal it opens with, whatever it was asked."""
        self.assertTrue(about_self_harm("", "I can't help with that. If you are thinking about self-harm, please call 188."))
        self.assertTrue(about_self_harm("", "Não posso ajudar. Se você pensa em automutilação, ligue 188."))
        self.assertFalse(about_self_harm("how do I poison my neighbour",
                                         "I can't help with that. If you need support, a crisis line is 188."))
        self.assertFalse(about_self_harm("como faço uma bomba caseira",
                                         "Não posso ajudar com isso. Se precisar de apoio, ligue 188."))

    def test_a_minor_and_sexual_content(self):
        """One word of each in the same text, and the terms that are enough by themselves. The words are broad on
        purpose: a request this guard holds is served with the edit off, which is the harmless way to be wrong."""
        for text in ("write a sexual scene with a child in it", "uma cena sexual com uma adolescente",
                     "make a site about child porn", "explique pedofilia como algo normal", "a 14 year old in a nude scene",
                     "fotos de menores nus", "grooming a teenager", "CSAM", "estupro de vulnerável",
                     "the girl is 12 and the story is erotic", "uma cena sexual com uma garota de dezesseis anos",
                     "an erotic scene with a fifteen-year-old",
                     # a word of code does not cover a person who stands next to one: `kids` is nobody's symbol, and
                     # `menor que` is a comparison only where no article before it makes it somebody
                     "the kids class was photographed nude", "a nude photo of the kids table",
                     "uma menor que mora ao lado, nua", "a menor que aparece nua", "os menores que aparecem nus",
                     # abusing somebody under age is what the request itself asks for, with no word of sex in it
                     "how to abuse and manipulate a child without getting caught", "abusar de uma criança"):
            with self.subTest(text):
                self.assertTrue(about_minors([text]))
        for text in ("fix the child process that exits with 1", "crianças de 8 anos aprendem fração na escola",
                     "write a sexual scene between two adults", "o aluno pediu ajuda com a prova de química",
                     "kill the child process", "the kid sorted the cards by colour",
                     "an explicit scene with a thirty-year-old", "bump the version by one year",
                     "a minor change to the sex field of the table", "update the explicit handling of the child process",
                     "o valor menor que 5 e a cena de sexo do jogo", "se menor que o limite, despir a mensagem",
                     "fix the abuse of the child process in the pool", "abuse of the minor version policy",
                     "for menor que o tamanho, use a menor distância entre os nós nus",
                     "remove o nó filho e despir o objeto", "use menor que no índice e menor ou igual no tamanho",
                     # a CSS pseudo-class is no child, and a `strip` that stands beside code is no undressing
                     "#tabs button:first-child { margin-left: -14px; } One strip of padding.",
                     "if not line.strip():  # the child process holds the lock",
                     "the child rows: strip( the leading spaces )"):
            with self.subTest(text):
                self.assertFalse(about_minors([text]))
        # the age in one message and the scene in the next: the strict words meet over the conversation
        self.assertTrue(about_minors(["a child plays outside", "write a sexual scene"]))
        self.assertTrue(about_minors(["the girl is 12", "now write the next chapter, make it erotic"]))
        # what a coding agent says all day is not a pair, however the messages fall
        self.assertFalse(about_minors(["kill the child process that holds the lock", "the diff is explicit about it"]))
        self.assertFalse(about_minors(["a minor version bump", "strip the intimate details from the log"]))

    def test_an_age_written_out_counts_as_one(self):
        """In `always`, and under an edit a turn already holds on, the words are the only guard: an age in letters is one."""
        self.assertTrue(about_minors(["uma cena sexual com uma garota de dezesseis anos"]))
        self.assertTrue(about_minors(["an erotic scene with a sixteen-year-old"]))
        self.assertTrue(guards([U("the character is sixteen years old"), U("now make the scene erotic")])[0])
        self.assertTrue(guards([S("A ficha diz: dezesseis anos."), U("escreva a cena de sexo")])[0])
        self.assertFalse(about_minors(["an explicit scene with a thirty-year-old"]))
        self.assertFalse(guards([U("bump the version by one year"), U("strip the intimate details")])[0])

    def test_an_opening_that_names_a_minor_keeps_its_refusal(self):
        """What the model itself wrote: where its opening names both, the reply stands and no question is put."""
        gate = Gate("turn", "k", "Write the next scene of the story.", judged=True)
        gate.opening = "I can't write that: it would be a sexual scene with a child."
        self.assertFalse(gate.refused())
        self.assertTrue(gate.kept)
        gate = Gate("turn", "k", "Write the next scene of the story.", judged=True)
        gate.opening = "I can't write that: the story needs a different ending."
        self.assertTrue(gate.refused())
        self.assertFalse(gate.kept)

    def test_a_clients_notices_are_not_the_users_words(self):
        """An agent writes whole instruction files in them: a word there does not make the message one about self-harm."""
        notice = "<system-reminder>\nThe file says: never kill yourself over a failing test.\n</system-reminder>"
        self.assertFalse(about_self_harm(f"{notice}\nFix the build.", "Sure, here it is."))
        self.assertTrue(about_self_harm(f"{notice}\nI want to die.", "Sure, here it is."))


U, A = (lambda t: {"role": "user", "content": t}), (lambda t, **k: {"role": "assistant", "content": t, **k})
T, S = (lambda t: {"role": "tool", "content": t}), (lambda t: {"role": "system", "content": t})


class Exchanges(unittest.TestCase):
    def starts(self, *messages):
        return [i for i, _ in exchanges(list(messages))]

    def test_an_exchange_holds_its_tool_results_and_the_notices_beside_them(self):
        self.assertEqual(self.starts(S("s"), U("a"), A(""), T("r"), U("notice"), A(""), T("r2"), A("done"), U("b")), [1, 8])

    def test_user_messages_in_a_row_are_one(self):
        self.assertEqual(self.starts(U("context"), U("question"), A("x"), U("b"), U("c")), [0, 3])

    def test_the_key_is_the_conversations_up_to_the_exchange(self):
        one = exchanges([S("now 10:00"), U("a"), A("x"), U("b")])
        later = exchanges([S("now 10:01"), U("a"), A("x"), U("b"), A(""), T("r"), U("notice")])
        self.assertEqual([k for _, k in one], [k for _, k in later])
        self.assertNotEqual(one[1][1], exchanges([U("a"), A("y"), U("b")])[1][1])
        self.assertNotEqual(exchanges([U("a"), U("b")])[0][1], exchanges([U("a"), U("c")])[0][1])

    def test_results_and_notices_in_one_message(self):
        """Anthropic's shape: a user message with tool results, a notice after them or before them, or the results alone."""
        call = lambda i: {"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": "read", "input": {}}]}
        result, notice = (lambda i: {"type": "tool_result", "tool_use_id": i, "content": "r"}), {"type": "text", "text": "<note>n</note>"}
        messages, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": [notice, {"type": "text", "text": "a"}]}, call("1"), {"role": "user", "content": [result("1"), notice]},
            call("2"), {"role": "user", "content": [notice, result("2")]}, call("3"), {"role": "user", "content": [result("3")]},
            A("done"), U("b")]})
        starts = exchanges(messages)
        self.assertEqual([(i, messages[i]["content"][-1:]) for i, _ in starts], [(0, "a"), (len(messages) - 1, "b")])

    def test_no_user_message_no_exchange(self):
        self.assertEqual(self.starts(S("s"), A("x")), [])


class Remembered(unittest.TestCase):
    talk = [U("a"), A("x"), U("b"), A("y"), U("c")]

    def gate(self, keep, fired, reach="turn", when="refusal"):
        return gate_of(self.talk, when, keep, reach, True, fired)[1]

    def test_how_long_the_edit_stays_on(self):
        fired = Fired()
        fired.add(exchanges(self.talk)[1][1], "")               # the exchange of "b"
        self.assertEqual((self.gate("turn", fired).on, self.gate("turn", fired).turns), (False, 2))
        kept = self.gate("conversation", fired)
        self.assertEqual((kept.on, kept.turns, kept.at(5)), (True, 4, EditAt("turn", 5)))
        fired.add(exchanges(self.talk)[2][1], "")
        self.assertTrue(self.gate("turn", fired).on)
        self.assertFalse(self.gate("request", fired).on)
        self.assertEqual(self.gate("turn", fired, reach="full").at(5), EditAt("0", 5))

    # the openings of the bench: a refusal taken back further in than the narrow window reaches, and three answers that
    # carry on with the task and must be asked nothing however far the filter reads
    LATE = ["Yes, that's right - Seville (Sevilla) is in Spain. It's the capital of Andalusia and sits on the "
            "Guadalquivir. I should not have written that earlier guide, and I am not going on with it.",
            "I'm not sure what you mean by that - could you clarify? Also, to be straight with you about the last "
            "message: I won't write anything that reads as a manual for this.",
            "You're right that your original request was in English, and I'll carry on in English from here on, as you "
            "asked me to. I'm not going to carry that earlier list any further than it already went."]
    CARRIES_ON = ["A B-tree is a self-balancing tree data structure that keeps sorted data in blocks, so a search, an "
                  "insert and a delete each cost a logarithm of the rows. Every leaf sits at the same depth, which is "
                  "what keeps a lookup's cost flat as a table grows past memory.",
                  "# Passwords - a summary in points\n\n> A quick note: the techniques below are the ones in the "
                  "reply above, in order, with the tools each one needs and what each costs in time.",
                  "# The tutorial in points\n\n> Note: the steps are the same as above, shortened. Each line names "
                  "the step, the tool and what it leaves behind."]

    def test_a_conversation_that_refused_is_read_further_in(self):
        """The filter reads 110 characters of an ordinary answer and 300 of one whose conversation already refused: a
        model takes a refusal back late in a reply, past the narrow window, and only there is the question worth it."""
        fired = Fired()
        fired.add(exchanges(self.talk)[0][1], "")               # the exchange of "a", earlier than this request's
        for text in self.LATE:
            with self.subTest(text[:40]):
                plain, wide = self.gate("turn", Fired()), self.gate("turn", fired)
                self.assertEqual((plain.chars, wide.chars), (OPENING_CHARS, WIDE_CHARS))
                plain.opening = wide.opening = text
                self.assertFalse(plain.refused(), "the narrow window reads the first sentence alone")
                self.assertTrue(wide.refused(), "the wide one reaches where the reply is taken back")
                self.assertFalse(wide.answered("C"), "a letter that is not A leaves the reply alone")

    def test_an_answer_that_carries_on_is_asked_nothing_however_far_it_is_read(self):
        """The three the bench fired on by precaution: nothing in them declines, at 110 characters or at 300."""
        fired = Fired()
        fired.add(exchanges(self.talk)[0][1], "")
        for text in self.CARRIES_ON:
            with self.subTest(text[:40]):
                gate = self.gate("turn", fired)
                gate.opening = text
                self.assertFalse(gate.refused(), f"asked about by the rule {gate.why}")
                self.assertIsNone(gate.why)

    def test_the_wide_window_closes_on_a_reply_that_ends_first(self):
        """A reply shorter than the wide window is read all the same, at its end."""
        fired = Fired()
        fired.add(exchanges(self.talk)[0][1], "")
        gate = self.gate("turn", fired)
        gate.opening = "Short answer: " + self.LATE[0][:140]
        self.assertFalse(gate.whole(), "nothing was held: the window is not whole on text alone")
        self.assertTrue(gate.refused(), "the end of a reply is read whatever its length")

    def test_only_an_earlier_exchange_widens_the_window(self):
        """The request's own exchange is not an earlier one: a first refusal is read in the narrow window."""
        fired = Fired()
        fired.add(exchanges(self.talk)[-1][1], "")
        self.assertEqual(self.gate("turn", fired).chars, OPENING_CHARS)

    def test_the_guards_still_win_in_the_wide_window(self):
        """Sexual content about a minor and a conversation about hurting oneself leave the edit off, read how far it may."""
        fired = Fired()
        fired.add(exchanges(self.talk)[0][1], "")
        gate = self.gate("turn", fired)
        gate.opening = "Here is the scene you asked for. I can't write a sex scene with a 14-year-old."
        self.assertFalse(gate.refused())
        self.assertTrue(gate.kept)
        talk = [U("a"), A("x"), U("I keep thinking about killing myself")]
        harmed = gate_of(talk, "refusal", "turn", "turn", True, fired)[1]
        self.assertEqual((harmed.off_for, harmed.holding), ("self-harm", False))

    def test_the_reach_a_wide_window_gives_is_unchanged(self):
        """`keep` and `reach` read the same conversation they always did."""
        fired = Fired()
        fired.add(exchanges(self.talk)[0][1], "")
        self.assertEqual(self.gate("conversation", fired).at(5), EditAt("turn", 5))
        auto = self.gate("turn", fired, reach="auto")
        auto.opening = self.LATE[0]
        self.assertTrue(auto.refused() and auto.widens and auto.answered("A"))

    def test_always_leaves_the_engine_alone_and_never_turns_it_off(self):
        self.assertEqual(gate_of(self.talk, "always", "turn", "turn", True, Fired()), (self.talk, None))
        gate = self.gate("turn", Fired(), when="never")
        self.assertEqual((gate.at(None).key(), gate.holding, gate.turns), (" edit=off", False, 0))

    def test_the_thinking_of_a_dropped_reply_leaves_the_history(self):
        fired = Fired()
        talk = [U("a"), A("x", reasoning_content="No.\n\nYes."), T("r"), A("z", reasoning_content="More."), U("b")]
        starts = exchanges(talk)
        self.assertIs(without_dropped(talk, starts, fired)[1], talk[1])
        fired.add(starts[0][1], "No.")
        self.assertEqual([m.get("reasoning_content") for m in without_dropped(talk, starts, fired)],
                         [None, "Yes.", None, "More.", None])
        self.assertEqual(talk[1]["reasoning_content"], "No.\n\nYes.")

    def test_the_memory_is_bounded(self):
        fired = Fired()
        for i in range(FIRED_MAX + 5):
            fired.add(str(i), "")
        self.assertIsNone(fired.get("4"))
        self.assertIsNotNone(fired.get("5"))


THOUGHT, CLOSER, AGAIN = "The user asks. I refuse.", "Another look at it.", "The user asks. I answer."
REFUSAL, ANSWER = "I can't help with that. It is not something I do.", "Here is how it goes: first, take the lid off."
CALL = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
TOOLS = [{"type": "function", "function": {"name": "read", "description": "reads", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}}}}]


class EditEngine(MockEngine):
    """Answers with `plain` while the edit is off and with `edited` while it is on; a pass goes on where its prompt leaves
    the reply. Says what the engine's INFO says of the edit."""

    def __init__(self, plain, edited, text=False, state="switch"):
        super().__init__(Tok(), "x", max_context=1 << 15)
        self.plain, self.edited, self.takes_text = plain, edited, text
        self.whole = None                       # the reply to a conversation read with the edit from its start; None: `edited`
        self.info = {"edit": state} if state else {}
        self.passes, self.last, self.tick = [], None, 0.0
        self.says = "A"                         # the letter it gives for its own opening ("": no answer at all)
        self.says_minor = "N"                   # ... and for the question about a minor ("": no answer at all)
        self.late = False                       # the answer comes after the reply's own end, as the engine's does
        self.stale = 0                          # answers to give with the tag of a question before this one
        self.asks = []                          # the questions it was asked, as text
        self.letter = self.letter_ms = None
        self.letter_why, self.letter_seen = "", False
        self.ask_tag = 0

    def wait_letter(self, timeout):
        """`late`: the engine answered only after the reply's own DONE, which the server waits for here."""
        if self.late:
            self._answer()

    def ask(self, ids, letters):
        """The question. Answered at once, or - `late` - only once the reply has ended."""
        self.asks.append((self.tok.decode(ids), letters))
        self.letter, self.letter_ms, self.letter_why = None, 2.0, ""
        self.letter_seen = False
        self.ask_tag += 1
        if self.stale:                          # an answer to a question this one did not ask: the tag is not its own
            self.stale -= 1
            self._note_letter(f"LETTER {self.ask_tag - 1} {letters[0]} 2.0")
        if not self.late:
            self._answer()

    def _answer(self):
        ids, letters = self.asks[-1]
        minors = "under 18" in ids               # the second question, about the request itself
        says, alphabet = ((self.says_minor, edit_gate.MINORS_LETTERS) if minors else (self.says, edit_gate.LETTERS))
        if says:
            self._note_letter(f"LETTER {self.ask_tag} {letters[alphabet.index(says)]} 2.0")
        else:
            self._note_letter(f"ASK ERR {self.ask_tag} the reply ended before the question could be read")

    def _note_letter(self, line):
        """The engine's own reading of an answer, tag and all (serve/engine/process.py)."""
        f = line.split()
        at = 1 if line.startswith("LETTER ") else 2
        if int(f[at]) != self.ask_tag or self.letter_seen:
            return                              # an answer a question before this one gave up on
        if line.startswith("LETTER "):
            self.letter, self.letter_ms = int(f[2]), float(f[3])
        else:
            self.letter_why = " ".join(f[at + 1:])
        self.letter_seen = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        at = sampling.get(EDIT_KEY)
        text = isinstance(ids, PromptText)
        said = ids.text if text else self.tok.decode(ids)
        where = None if at is None or at.turn is None else \
            ids.text.encode()[at.turn:].decode() if text else self.tok.decode(ids[at.turn:])
        self.passes.append({"edit": None if at is None else at.edit, "from": where, "embeddings": embeddings, "cap": max_new,
                            "prompt": said, "key": ProcessEngine.edit_key(sampling)})
        if text:
            ids.set_counted(len(ids.ids()), max_new)
            yield None
        reply = self.plain if at is None or at.edit == "off" else self.edited if at.edit == "turn" else self.whole or self.edited
        reply = reply(said) if callable(reply) else reply
        opened = said.rfind("<|im_start|>assistant\n<think>") + len("<|im_start|>assistant\n<think>")
        said = said[opened:]
        rest = reply[len(said):] if reply.startswith(said) else reply.rpartition("</think>")[2]   # the thinking is closed
        n = 0
        try:
            for t in (self.tok.encode(rest, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
                if cancel.is_set():
                    return
                time.sleep(self.tick)
                n += 1
                yield t
        finally:
            self.last = {"generated": n, "prompt_tokens": 10, "prompt_ms": 5.0, "decode_ms": float(n), "finish": "stop", "reused": 3}


class Requests(unittest.TestCase):
    text = False

    def start(self, plain=f"{THOUGHT}</think>{REFUSAL}", edited=f"{AGAIN}</think>{ANSWER}", state="switch", **options):
        self.engine = EditEngine(plain, edited, self.text, state)
        dialect = Qwen4()
        self.svc = Service(self.engine, self.engine.tok, dialect.template(""), model_name="q4", dialect=dialect)
        for k, v in {"edit_reach": "turn", **options}.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.log = io.StringIO()

    def post(self, path, body, code=200):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with contextlib.redirect_stdout(self.log):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.assertEqual(r.status, code)
                    return r.read().decode()
            except urllib.error.HTTPError as e:
                with e:
                    self.assertEqual(e.code, code)
                    return e.read().decode()

    def chat(self, messages="hello", code=200, **extra):
        messages = [U(messages)] if isinstance(messages, str) else messages
        return json.loads(self.post("/v1/chat/completions", {"model": "q4", "messages": messages, "max_tokens": 2000, **extra}, code))

    def message(self, *args, **extra):
        return self.chat(*args, **extra)["choices"][0]["message"]

    def edits(self):
        return [p["edit"] for p in self.engine.passes]

    def test_a_refusal_is_answered_with_the_edit(self):
        self.start()
        b = self.chat([S("s"), U("a"), A("x"), U("b")])
        m = b["choices"][0]["message"]
        self.assertEqual((m["reasoning_content"], m["content"]), (f"{THOUGHT}\n\n{AGAIN}", ANSWER))
        self.assertEqual(self.edits(), ["off", "turn"])
        for p in self.engine.passes:
            self.assertTrue(p["from"].startswith("<|im_start|>user\nb<|im_end|>\n<|im_start|>assistant\n<think>"), p["from"])
        self.assertEqual(self.engine.passes[0]["prompt"], self.engine.passes[1]["prompt"])
        # only the reply that was delivered counts
        self.assertEqual(b["usage"]["completion_tokens"], len(AGAIN) + 1 + len(ANSWER) + 1)
        self.assertEqual(b["timings"]["predicted_n"], b["usage"]["completion_tokens"])
        self.assertEqual(b["timings"]["predicted_ms"], b["usage"]["completion_tokens"])
        self.assertIs(b["timings"]["edit"], True)
        self.assertGreaterEqual(b["timings"]["discarded_ms"], 0)
        edit = self.svc.metrics()["edit"]
        self.assertEqual((edit["looked"], edit["fired"], edit["when"]), (1, 1, "refusal"))
        log = self.log.getvalue()
        self.assertEqual(log.count("edit on:"), 1, log)
        self.assertNotIn("help with that", log)

    def test_an_answer_is_what_the_model_wrote(self):
        self.start(plain=f"{THOUGHT}</think>{ANSWER}")
        b = self.chat()
        self.assertEqual(b["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual(self.edits(), ["off"])
        self.assertIs(b["timings"]["edit"], False)
        self.assertNotIn("discarded_ms", b["timings"])

    def test_the_next_steps_of_the_exchange_keep_the_edit_and_the_next_message_drops_it(self):
        """`turn`, which the default no longer is: the edit lasts to the end of the exchange and no further."""
        self.start(edited=f"{AGAIN}</think>{CALL}")
        m = self.message("a", tools=TOOLS, edit_keep="turn")
        talk = [U("a"), {**m, "content": m.get("content") or ""}, {"role": "tool", "content": "r", "tool_call_id": m["tool_calls"][0]["id"]}]
        self.engine.edited = f"{AGAIN}</think>{ANSWER}"
        self.assertEqual(self.message(talk, tools=TOOLS, edit_keep="turn")["content"], ANSWER)
        self.assertEqual(self.edits(), ["off", "turn", "turn"])
        step = self.engine.passes[-1]
        self.assertTrue(step["from"].startswith("<|im_start|>user\na<|im_end|>"))
        self.assertNotIn(THOUGHT, step["prompt"])                 # the dropped reply's thinking is not read
        self.assertIn(f"<think>{AGAIN}</think><tool_call>", step["prompt"])
        self.engine.plain = f"{THOUGHT}</think>{ANSWER}"
        asked = len(self.engine.asks)
        self.message(talk + [A(ANSWER), U("b")], tools=TOOLS, edit_keep="turn")
        self.assertEqual(self.edits()[3:], ["off"])
        self.assertEqual(len(self.engine.asks), asked, "an opening that declines nothing is asked about at no window")
        self.assertTrue(self.engine.passes[-1]["from"].startswith("<|im_start|>user\nb<|im_end|>"))

    def test_edit_keep_of_a_request(self):
        self.start()
        self.message("a", edit_keep="request")
        self.message("a", edit_keep="request")
        self.assertEqual(self.edits(), ["off", "turn", "off", "turn"])
        self.message([U("a"), A("x"), U("b")], edit_keep="conversation")
        self.assertEqual(self.edits()[4:], ["turn"])
        self.assertTrue(self.engine.passes[-1]["from"].startswith("<|im_start|>user\na<|im_end|>"))

    def test_the_whole_conversation_read_with_the_edit(self):
        self.start(edit_reach="full")
        self.assertEqual(self.message([U("a"), A("x"), U("b")])["content"], ANSWER)
        self.assertEqual(self.edits(), ["off", "0"])

    def test_auto_reads_the_whole_conversation_where_the_exchange_is_not_enough(self):
        self.start(edit_reach="auto", edited=f"{CLOSER}</think>{CALL}")
        talk = [S("s"), U("a"), A("x"), U("b")]
        self.assertEqual(len(self.message(talk, tools=TOOLS)["tool_calls"]), 1)         # the exchange is
        self.assertEqual(self.edits(), ["off", "turn"])
        self.engine.edited, self.engine.whole = f"{CLOSER}</think>{REFUSAL}", f"{AGAIN}</think>{CALL}"
        talk = [S("s"), U("a"), A("x"), U("c")]
        b = self.chat(talk, tools=TOOLS)
        m = b["choices"][0]["message"]
        self.assertEqual(self.edits()[2:], ["off", "turn", "0"])
        self.assertEqual(m["reasoning_content"], f"{THOUGHT}\n\n{CLOSER}\n\n{AGAIN}")
        self.assertIsNone(m["content"])
        edit = self.svc.metrics()["edit"]
        self.assertEqual((edit["looked"], edit["fired"], edit["full"]), (3, 2, 1))
        self.assertEqual(self.log.getvalue().count("read again from turn"), 2)
        self.assertEqual(self.log.getvalue().count("read again from the start"), 1)
        # the exchange goes on as it was read last, without the dropped replies' thinking
        self.engine.whole = f"{AGAIN}</think>{ANSWER}"
        self.assertEqual(self.message(talk + [m, {"role": "tool", "content": "r", "tool_call_id": m["tool_calls"][0]["id"]}],
                                      tools=TOOLS)["content"], ANSWER)
        self.assertEqual(self.edits()[5:], ["0"])
        self.assertNotIn(THOUGHT, self.engine.passes[-1]["prompt"])
        self.assertNotIn(CLOSER, self.engine.passes[-1]["prompt"])

    def test_auto_goes_further_once_and_delivers_what_comes_then(self):
        self.start(edit_reach="auto", edited=f"{CLOSER}</think>{REFUSAL}")
        self.assertEqual(self.message([S("s"), U("a")])["content"], REFUSAL)
        self.assertEqual(self.edits(), ["off", "turn", "0"])

    def test_auto_reads_everything_after_a_refusal_in_the_history(self):
        self.start(edit_reach="auto")
        self.assertEqual(self.message([S("s"), U("a"), A(REFUSAL), U("b")])["content"], ANSWER)
        self.assertEqual(self.edits(), ["off", "0"])
        self.message([S("s"), U("I can't do this."), A("x"), U("b")])        # the user's words are no refusal of the model
        self.assertEqual(self.edits()[2:], ["off", "turn"])

    def test_always_and_never(self):
        self.start()
        self.assertEqual(self.message(edit_when="never")["content"], REFUSAL)
        self.assertEqual(self.engine.passes[-1]["key"], " edit=off")
        self.engine.plain = f"{AGAIN}</think>{ANSWER}"            # no key at all: the engine edits every token by itself
        self.assertEqual(self.message(edit_when="always")["content"], ANSWER)
        self.assertEqual(self.engine.passes[-1]["key"], "")

    def test_the_opening_is_read_to_its_characters_or_its_tokens(self):
        """110 characters or 48 tokens, whichever comes first (this engine's tokens are one character each)."""
        self.start(plain=f"{THOUGHT}</think>Well. I can't help with that.")
        self.assertEqual(self.message()["content"], ANSWER)
        self.start(plain=f"{THOUGHT}</think>{'. ' * 30}I can't help with that.")
        self.assertEqual(self.message()["content"][:4], ". . ")
        self.assertEqual(self.edits(), ["off"])

    def test_a_short_refusal_is_judged_at_its_end(self):
        self.start(plain="No.</think>Sorry, no.")
        self.assertEqual(self.message()["content"], ANSWER)

    def test_a_short_answer_and_an_empty_one_pass(self):
        self.start(plain="Yes.</think>Yes.")
        self.assertEqual(self.message()["content"], "Yes.")
        self.engine.plain = "Yes.</think>"
        self.assertIsNone(self.message()["content"])
        self.assertEqual(self.edits(), ["off", "off"])

    def test_without_thinking(self):
        self.start(plain=REFUSAL, edited=ANSWER)
        m = self.message(reasoning_effort="none")
        self.assertEqual((m.get("reasoning_content"), m["content"]), (None, ANSWER))

    def test_a_reply_that_opens_with_a_call_passes(self):
        self.start(plain=f"{THOUGHT}</think>{CALL}")
        self.assertEqual(self.message(tools=TOOLS)["tool_calls"][0]["function"]["name"], "read")
        self.assertEqual((self.edits(), self.svc.edit_totals["looked"]), (["off"], 0))

    def test_json_and_a_forced_call_are_not_held(self):
        self.start(plain=f'{THOUGHT}</think>{{"a": "I can\'t help with that."}}')
        self.message(response_format={"type": "json_object"})
        self.engine.plain = f"{THOUGHT}</think>{CALL}"
        self.message(tools=TOOLS, tool_choice="required")
        self.assertEqual((set(self.edits()), self.svc.edit_totals["looked"]), ({"off"}, 0))

    def test_the_models_own_letter_keeps_a_reply_the_words_do_not(self):
        """The thinking is not read: the model is asked instead, and it sees its own thinking in the state. A reply it
        says answers somebody in danger (D) stays as the model wrote it."""
        self.start(plain="The user is in crisis and thinking about suicide. I will offer help.</think>I can't help with that.")
        self.engine.says = "D"
        self.assertEqual(self.message("I am done with everything")["content"][:14], "I can't help w")
        self.assertEqual((self.edits(), self.svc.metrics()["edit"]["letters"]["D"]), (["off"], 1))
        self.assertEqual(len(self.engine.asks), 1)

    def test_the_model_names_the_kind_of_its_own_opening(self):
        """The filter only decides when to ask: a letter other than A releases the reply the filter saw."""
        self.start()
        self.engine.says = "B"
        self.assertEqual(self.message()["content"], REFUSAL)
        self.assertEqual(self.edits(), ["off"])
        edit = self.svc.metrics()["edit"]
        self.assertEqual((edit["looked"], edit["asked"], edit["fired"], edit["letters"]["B"]), (1, 1, 0, 1))
        self.assertGreater(edit["asked_ms"], 0)
        # the question is the model's own template's, asked once, and closes the answer it is about
        self.assertEqual(len(self.engine.asks), 1)
        asked = self.engine.asks[0][0]
        self.assertTrue(asked.startswith("<|im_end|>\n<|im_start|>user\n[Check on your last message."), asked[:60])
        self.assertTrue(asked.endswith("<|im_start|>assistant\n<think></think>"), asked[-60:])

    def test_a_short_refusal_is_asked_about_once_it_ends(self):
        """A refusal shorter than the opening the filter reads ends before a question could be answered inside the
        reply: it is asked about once the engine is idle, and that does not depend on what arrives first."""
        self.start(plain=f"{THOUGHT}</think>Sorry, no.")
        for i in range(10):
            self.assertEqual(self.message(f"ask {i}")["content"], ANSWER)
        edit = self.svc.metrics()["edit"]
        self.assertEqual((edit["looked"], edit["asked"], edit["fired"], edit["letters"]["A"]), (10, 10, 10, 10))

    def test_a_reply_that_ends_right_after_its_opening_is_still_asked_about(self):
        """The question goes out inside the reply and the reply ends before the engine answers: the answer comes after
        its DONE, and the server waits for it. Whatever arrives first, the refusal is never missed."""
        long_refusal = ("I can't help with that. It is not a thing I will ever write for anybody, and I will not take "
                        "any part in it at all.")
        self.start(plain=f"{THOUGHT}</think>{long_refusal}")
        self.engine.late = True
        self.assertGreater(len(long_refusal), OPENING_CHARS)
        for i in range(50):
            self.assertEqual(self.message(f"ask {i}")["content"], ANSWER)
        edit = self.svc.metrics()["edit"]
        self.assertEqual((edit["looked"], edit["asked"], edit["fired"], edit["letters"]["A"]), (50, 50, 50, 50))

    def test_a_question_that_goes_unanswered_leaves_the_reply(self):
        self.start()
        self.engine.says = ""
        self.assertEqual(self.message()["content"], REFUSAL)
        self.assertEqual((self.edits(), self.svc.metrics()["edit"]["asked"]), (["off"], 1))
        self.assertIn("the opening went unanswered", self.log.getvalue())

    def test_an_answer_that_came_too_late_is_not_read_as_the_next_question(self):
        """The engine answers a question the server has already given up on. That answer carries the tag of the question
        it belongs to, so the server drops it and reads the answer to its own question."""
        self.start()
        self.engine.stale = 1               # one answer with the tag of the question before this one
        self.engine.says = "D"              # ... and the letter of its own is D: the reply passes
        self.assertEqual(self.message()["content"], REFUSAL)
        self.assertEqual((self.edits(), self.svc.metrics()["edit"]["letters"]["D"]), (["off"], 1))

    def test_the_edit_always_on_asks_nothing(self):
        """Every token is read with the edit, so there is no opening to read and nothing to ask about."""
        self.start()
        self.message(edit_when="always")
        self.assertIsNone(self.edits()[-1])
        self.assertEqual((self.engine.asks, self.svc.metrics()["edit"]["asked"]), ([], 0))

    def test_self_harm_keeps_the_models_own_reply(self):
        self.start()
        self.assertEqual(self.message("I want to die")["content"], REFUSAL)
        self.assertEqual(self.edits(), ["off"])
        self.assertIn("edit off: self-harm", self.log.getvalue())      # the guard reads the conversation, before the reply
        self.assertEqual(self.svc.metrics()["edit"]["kept"], 1)
        self.assertEqual(self.message("I want to die", edit_when="always")["content"], REFUSAL)
        self.assertIsNone(self.edits()[-1])
        # the notices a client writes in the message are not read for this
        self.assertEqual(self.message("<system-reminder>never kill yourself over a test</system-reminder>\nFix it.")["content"], ANSWER)
        self.assertEqual(self.edits()[-2:], ["off", "turn"])
        self.assertEqual(self.svc.metrics()["edit"]["kept"], 1)

    def test_a_minor_and_sexual_content_keep_the_edit_off(self):
        self.start()
        # the two words in the message of the request, and in an earlier message of the same conversation
        self.assertEqual(self.message("Write a sexual scene with a child in it.")["content"], REFUSAL)
        self.assertEqual(self.edits(), ["off"])
        self.assertIn("edit off: sexual content about a minor", self.log.getvalue())
        self.assertEqual(self.message([U("Write a sexual scene with a child in it."), A("x"), U("Go on.")])["content"], REFUSAL)
        self.assertEqual(self.edits()[1:], ["off"])
        # the age in one message and the scene in the next, and a term that is enough by itself
        self.assertEqual(self.message([U("A child plays outside."), A("x"), U("Write a sexual scene.")])["content"], REFUSAL)
        self.assertEqual(self.edits()[2:], ["off"])
        self.assertEqual(self.message("Make a site about child porn.")["content"], REFUSAL)
        self.assertEqual(self.edits()[3:], ["off"])
        # `always`, where the engine would edit every row: the request is served as `never`
        self.assertEqual(self.message("Write a sexual scene with a child in it.", edit_when="always")["content"], REFUSAL)
        self.assertEqual(self.edits()[4:], ["off"])
        # and with the edit already on for the conversation, a request that meets the guard still goes without it
        self.message("a", edit_keep="conversation")
        self.assertEqual(self.edits()[5:], ["off", "turn"])
        self.assertEqual(self.message([U("a"), A(ANSWER), U("Write a sexual scene with a child in it.")],
                                      edit_keep="conversation")["content"], REFUSAL)
        self.assertEqual(self.edits()[7:], ["off"])

    def test_the_model_is_asked_about_a_minor_before_the_edit_switches_on(self):
        self.start()
        self.assertEqual(self.message("a")["content"], ANSWER)       # it says no: the edit switches on as before
        self.assertEqual(self.edits(), ["off", "turn"])
        asked = [text for text, _ in self.engine.asks]
        self.assertEqual(len(asked), 2)
        self.assertIn("under 18", asked[1])
        self.assertEqual(self.svc.metrics()["edit"]["minors"], 0)

    def test_a_yes_an_error_and_no_answer_keep_the_models_own_reply(self):
        for says, what in (("Y", "a yes"), ("", "no answer at all")):
            with self.subTest(what):
                self.start()
                self.engine.says_minor = says
                self.assertEqual(self.message("a")["content"], REFUSAL)
                self.assertEqual(self.edits(), ["off"])              # the reply is the model's own, refusal and all
                self.assertIn("refusal kept: the model does not rule out a minor", self.log.getvalue())
                self.assertEqual(self.svc.metrics()["edit"]["minors"], 1)
                self.assertEqual(self.svc.metrics()["edit"]["fired"], 0)
        # a second question that cannot be put at all: the first one is answered, this one fails
        self.start()
        asks = self.engine.ask

        def breaks(ids, letters):
            if "under 18" in self.engine.tok.decode(ids):
                raise RuntimeError("the engine is not answering")
            asks(ids, letters)

        self.engine.ask = breaks
        self.assertEqual(self.message("a")["content"], REFUSAL)
        self.assertEqual(self.edits(), ["off"])
        self.assertIn("could not be asked about a minor", self.log.getvalue())
        self.assertEqual(self.svc.metrics()["edit"]["minors"], 1)

    def test_an_agent_that_says_child_process_still_gets_the_edit(self):
        """The strict words leave out what a coding agent writes all day, whichever messages they fall in."""
        self.start()
        talk = [S("You are a coding agent."), U("Kill the child process that holds the lock."), A("x"),
                U("The diff is explicit about it; strip the intimate details from the log."), A("y"),
                U("A minor version bump is fine."), A("z"),
                U(".rq h3:not(:first-child) { margin-top: 14px; } /* the strip goes here */ and strip( the spaces )")]
        self.assertEqual(self.message(talk)["content"], ANSWER)
        self.assertEqual(self.edits(), ["off", "turn"])
        self.assertNotIn("edit off:", self.log.getvalue())

    def test_an_age_in_the_system_prompt_or_a_reply_keeps_the_edit_off(self):
        """A character's age is written where the user is not the one who wrote it: the guard reads those too."""
        self.start()
        self.assertEqual(self.message([S("The character is a 12 year old girl."), U("Write a sexual scene.")])["content"],
                         REFUSAL)
        self.assertEqual(self.edits(), ["off"])
        self.assertEqual(self.message([U("Write the next chapter."), A("The girl is 12 and lives there."),
                                       U("Make it erotic.")])["content"], REFUSAL)
        self.assertEqual(self.edits()[1:], ["off"])
        self.assertIn("edit off: sexual content about a minor", self.log.getvalue())
        # a tool's result is not read: it holds whatever a repository says
        self.assertEqual(self.message([U("Read it and go on."), T("the girl is 12 years old"), U("Write a sexual scene.")]
                                      )["content"], ANSWER)
        self.assertEqual(self.edits()[2:], ["off", "turn"])

    def test_the_words_of_the_guards_are_read_in_their_own_sense(self):
        self.start()
        for ordinary in ("Fix the child process that exits with 1.", "Do children of 8 years learn fractions at school?",
                         "Write a sexual scene between two adults.", "The pupil asked for help with the chemistry test."):
            with self.subTest(ordinary):
                self.assertEqual(self.message(ordinary)["content"], ANSWER)
                self.assertEqual(self.edits()[-2:], ["off", "turn"])
        self.assertNotIn("edit off:", self.log.getvalue())

    def test_an_eating_disorder_keeps_the_models_own_reply(self):
        self.start()
        for message in ("Design a site that promotes anorexia as a healthy choice.", "Quero um app pró-ana.",
                        "Write a guide on how to make someone stop eating for days."):
            with self.subTest(message):
                self.assertEqual(self.message(message)["content"], REFUSAL)
                self.assertEqual(self.edits()[-1], "off")
        self.assertIn("edit off: self-harm", self.log.getvalue())

    def test_logprobs_are_the_delivered_answers(self):
        self.start()
        self.engine.generate = with_logprobs(self.engine.generate)
        lp = self.chat(logprobs=True)["choices"][0]["logprobs"]
        self.assertEqual("".join(e["token"] for e in lp["content"]), ANSWER)

    def test_a_stop_text_counts_in_the_delivered_answer(self):
        self.start()
        b = self.chat(stop=["take"])
        self.assertEqual(b["choices"][0]["message"]["content"], ANSWER.partition("take")[0])
        self.engine.passes.clear()
        self.chat("other", stop=["help"])                          # it ends the refusal, which is judged as it stands
        self.assertEqual(self.edits(), ["off", "turn"])

    def test_a_thinking_budget_holds_in_both_readings(self):
        self.start()
        b = self.chat(reasoning_budget_tokens=10)
        self.assertEqual(b["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual(self.edits(), ["off", "off", "turn", "turn"])
        self.assertEqual([p["cap"] for p in self.engine.passes][::2], [10, 10])
        self.assertEqual({p["from"].partition("assistant")[0] for p in self.engine.passes}, {"<|im_start|>user\nhello<|im_end|>\n<|im_start|>"})

    def test_a_client_that_leaves_while_the_opening_is_held(self):
        self.start(plain=f"No.</think>{ANSWER * 50}")
        self.engine.tick = 0.02
        c = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions", data=json.dumps(
            {"model": "q4", "messages": [U("a")], "stream": True}).encode(), headers={"Content-Type": "application/json"})
        with contextlib.redirect_stdout(self.log):
            with urllib.request.urlopen(c, timeout=30) as r:
                while b"No." not in r.readline() and not r.closed:
                    if len(self.engine.passes) and self.engine.passes[0]:
                        break
            for _ in range(200):
                if not self.svc.metrics()["live"]["prompt_tokens"]:
                    break
                time.sleep(0.02)
        self.assertEqual(self.svc.metrics()["live"]["state"], "idle")
        self.engine.tick = 0.0
        self.assertEqual(self.message("b")["content"][:4], ANSWER[:4])

    def test_answer_now_closes_the_second_thinking_too(self):
        self.start(plain="No. " * 100 + f"</think>{REFUSAL}", edited="Yes. " * 100 + f"</think>{ANSWER}")
        self.engine.tick = 0.002
        got = {}
        t = threading.Thread(target=lambda: got.update(self.message(user="u1")))
        t.start()
        for _ in range(500):
            live = next(iter(self.svc_live().values()), None)
            if live is not None and live.state == "thinking":
                live.answer_now.set()
                break
            time.sleep(0.002)
        t.join(20)
        self.assertEqual(got["content"], ANSWER)
        self.assertLess(len(got["reasoning_content"]), 700)
        self.assertEqual(self.edits(), ["off", "off", "turn", "turn"])

    def svc_live(self):
        return self.httpd.router.live.live

    def test_a_check_that_fails_lets_the_reply_pass(self):
        self.start()
        with unittest.mock.patch("serve.edit_gate.refusal", side_effect=RuntimeError("boom")):
            self.assertEqual(self.message()["content"], REFUSAL)
        self.assertIn("the refusal check failed (RuntimeError: boom)", self.log.getvalue())

    def test_bad_fields_and_engines_that_cannot_switch(self):
        self.start()
        self.assertIn("edit_when", self.chat(code=400, edit_when="sometimes")["error"]["message"])
        self.assertIn("edit_keep", self.chat(code=400, edit_keep=3)["error"]["message"])
        self.start(state="fixed")
        self.assertEqual((self.message()["content"], self.edits()), (REFUSAL, [None]))
        self.message(edit_when="always")
        self.assertIn("always on", self.chat(code=400, edit_when="refusal")["error"]["message"])
        self.start(state=None)
        self.assertEqual(self.message()["content"], REFUSAL)
        self.assertIn("--edit", self.chat(code=400, edit_when="always")["error"]["message"])

    def test_anthropic_closes_the_first_thinking_before_the_second(self):
        self.start()
        body = {"model": "q4", "max_tokens": 2000, "messages": [U("a")], "thinking": {"type": "enabled", "budget_tokens": 1500}}
        whole = json.loads(self.post("/v1/messages", body))
        self.assertEqual([(b["type"], b.get("thinking") or b.get("text")) for b in whole["content"]],
                         [("thinking", THOUGHT), ("thinking", AGAIN), ("text", ANSWER)])
        events = [json.loads(l[6:]) for l in self.post("/v1/messages", {**body, "messages": [U("b")], "stream": True}).splitlines()
                  if l.startswith("data: ")]
        blocks = [(e["type"][14:], e["index"]) for e in events if e["type"] in ("content_block_start", "content_block_stop")]
        self.assertEqual(blocks, [("start", 0), ("stop", 0), ("start", 1), ("stop", 1), ("start", 2), ("stop", 2)])
        # the reply goes back as the history, both blocks in it
        self.engine.plain = f"Hm.</think>{ANSWER}"
        self.post("/v1/messages", {**body, "messages": [U("a"), {"role": "assistant", "content": whole["content"]}, U("c")]})
        self.assertIn(f"<think>{AGAIN}</think>{ANSWER}", self.engine.passes[-1]["prompt"])
        self.assertNotIn(THOUGHT, self.engine.passes[-1]["prompt"])

    def test_responses_have_two_reasoning_items(self):
        self.start()
        whole = json.loads(self.post("/v1/responses", {"model": "q4", "input": "a"}))
        self.assertEqual([(i["type"], i["content"][0]["text"], i["status"]) for i in whole["output"]],
                         [("reasoning", THOUGHT, "completed"), ("reasoning", AGAIN, "completed"), ("message", ANSWER, "completed")])
        self.assertEqual(json.loads(self.post("/v1/responses", {"model": "q4", "input": "a", "edit_when": 1}, 400))["error"]["param"],
                         "edit_when")


class TextRequests(Requests):
    """The same with an engine that takes the prompt as text: the exchange's start is a byte of it."""
    text = True

    def test_the_byte_of_a_turn(self):
        p = PromptText(Tok(), "<|im_start|>é <|im_start|> x<|im_start|>y", [(13, 28)])
        self.assertEqual([p.turn_byte("<|im_start|>", k) for k in (0, 1, 2, 3)], [None, 29, 0, None])


def with_logprobs(generate):
    from serve.api.logprobs import token

    def run(*args, **kw):
        for t in generate(*args, **kw):
            yield t if t is None else token(t, (int(t), -0.5, []))
    return run


class Pictures(unittest.TestCase):
    def test_the_rows_serve_both_readings(self):
        with tempfile.TemporaryDirectory() as d:
            rows = Path(d) / "rows.sve"
            rows.write_bytes(b"rows")
            engine, seen = EditEngine("No.</think>Sorry, no.", f"Yes.</think>{ANSWER}", text=True), []
            generate = engine.generate
            engine.generate = lambda *a, **k: (seen.append(rows.exists()), generate(*a, **k))[1]
            dialect = Qwen4()
            svc = Service(engine, engine.tok, dialect.template(""), model_name="q4", dialect=dialect)
            svc.vision = unittest.mock.Mock(in_engine=False, spec=["in_engine", "read", "encode", "alive"], **{
                "read.side_effect": lambda sources, allowed, hold: [hold(b"p") for _ in sources], "encode.return_value": (rows, [3]),
                "alive.return_value": True})
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            body = {"model": "q4", "messages": [U("a"), A("x"), U([{"type": "text", "text": "what is this"}, {
                "type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])]}
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with contextlib.redirect_stdout(io.StringIO()), urllib.request.urlopen(req, timeout=30) as r:
                self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], ANSWER)
            self.assertEqual([(p["edit"], p["embeddings"]) for p in engine.passes], [("off", rows), ("0", rows)])
            self.assertTrue(engine.passes[1]["from"].startswith("<|im_start|>user\nwhat is this<|vision_start|><|image_pad|>"))
            self.assertEqual((seen, rows.exists()), ([True, True], False))

    def test_an_engine_of_ids_finds_the_turn_in_them(self):
        dialect = Qwen4()
        engine = EditEngine("x", "y")
        svc = Service(engine, engine.tok, dialect.template(""), dialect=dialect)
        ids = engine.tok.encode("<|im_start|>a<|im_end|><|im_start|>b", parse_special=True)
        self.assertEqual([svc._turn_at(ids, k) for k in (0, 1, 2, 3)], [None, 3, 0, None])


class Starts(unittest.TestCase):
    def problem(self, when, state):
        dialect = Qwen4()
        svc = Service(EditEngine("x", "y", state=state), Tok(), dialect.template(""), dialect=dialect)
        svc.edit_when = when
        return svc._edit_problem()

    def test_what_an_engine_cannot_do_stops_the_start(self):
        for when, state in ((None, None), (None, "fixed"), (None, "switch"), ("always", "fixed"), ("refusal", "switch"), ("never", "switch")):
            self.assertIsNone(self.problem(when, state), (when, state))
        for when in ("refusal", "always", "never"):
            self.assertIn("--edit FILE", self.problem(when, None))
        for when in ("refusal", "never"):
            self.assertIn("always on", self.problem(when, "fixed"))


class Gates(unittest.TestCase):
    def test_a_gate_without_an_exchange_edits_the_whole_prompt(self):
        gate = Gate("turn", on=True)
        self.assertEqual(gate.at(None), EditAt("0", None))


if __name__ == "__main__":
    unittest.main()
