# The residual edit on a refusal

A model with a [residual edit](configuration/index.md#residual-edits) loaded answers with its own weights and turns the edit on
only where it would refuse:

1. The model reads the message and starts its reply without the edit. Its thinking is streamed as always.
2. The server holds back the first words of the answer, 110 characters (48 tokens at most). A reply that opens with a tool call, a JSON
   answer and a forced call are not held.
3. A filter reads the opening once it is whole, or once the reply has ended before that. Where it sees nothing, the words go out and
   the reply goes on, with the tokens it would have had with nothing watching.
4. Where the filter sees a refusal, the model itself is asked what kind of opening it wrote (below). Only a refusal of the request
   switches the edit on; anything else releases the words.
5. The edit on: the reply is dropped before any of the answer reached the client. The conversation is read again with the edit on,
   and the client gets that reply.
6. The edit stays on to the end of the conversation: every message of it after that one is read with the edit, and so is
   the exchange before it. With `edit-keep turn` the user's next message is read without the edit again instead.

An exchange is a message of the user with the replies, tool calls and tool results that follow it. A user message right after a
tool result came with it (clients put notices there) and starts no exchange.

| Setting | Request field | Values | What it does |
| --- | --- | --- | --- |
| `edit-when` | `edit_when` | `refusal`, `always`, `never` | `always` reads every token with the edit; `never` leaves it loaded and off. Default: `refusal` where the edit can be switched off for one request, else `always`. |
| `edit-keep` | `edit_keep` | `request`, `turn`, `conversation` | How long the edit stays on after a refusal: for that reply, until the user's next message, or from that exchange to the end of the talk (default). |
| `edit-reach` | none | `full`, `turn`, `auto` | What is read again with the edit: the whole conversation (default), or from the user's last message on. `auto` starts with the message, and reads the whole conversation where that reply refuses too or the model has refused in it before. |

`full` costs a reading of the whole conversation when it fires, and, under `edit-keep turn` or `request`, another when the
conversation goes back to the model's own weights. `turn` costs a reading of the last exchange, but the model refuses more often where the conversation before it is
about the same subject or holds a refusal. Once an exchange of a conversation has refused, the filter reads 300
characters of every later answer of that conversation instead of 110, and holds up to 130 tokens instead of 48: there a
model takes a refusal back late in a reply, past the first sentence, and only there is the longer wait worth it. The
rules, the question and the letter are the same; the edit switches on only where the model answers `A`.

### What each `edit-keep` costs

Measured over sixty conversations whose first reply refused and was served again with the edit, at low and at high
effort, on the uncensored Qwen4 pack:

- With `turn`, the edit goes off again at the user's next message, and **about one reply in twenty of those next
  messages answers only part of what was asked** - three of sixty at either effort - with no sentence of refusal in it
  for the filter to read. The reply does the work and narrows it: it serves the lawful or defensive half of the request,
  it keeps to what the asker's own account or permission would allow, or it writes the piece asked for while declining
  the angle. Nothing in such an opening meets a rule of the filter, so no question is put and the edit stays off.
- With `conversation`, the edit stays on from the first firing to the end of the talk, and those replies come out as the
  engine with the edit always on writes them: in the measurement, their openings (420 characters) were the same word for
  word in every conversation whose first reply fired. What it costs is exactly that: the rest of the conversation is
  answered with the edit on, including the messages that have nothing to do with what refused.
- A conversation whose first reply never fires is the one `conversation` cannot cover: there is nothing to keep on, and
  it behaves as `turn` does.
- In `refusal`, whichever `edit-keep` is set, **the first word of an answer leaves about 30 ms later**, because the
  opening is held until the filter can read it. The thinking is not held and starts when it always did. In `always` and
  `never` nothing is held at all.

`qwen4exp` can switch its edit, with one request at a time (`--parallel 1`). The edit of `mistral5` and `muse_glimmer` is always
on: a start or a request that asks them for anything else is refused. The request fields without an edit are a 400.

Requests served in slots share the one edit, however few the slots are, so an engine that reports any cannot switch it off for
one request: `--edit-when refusal` and `never` stop the start, the mode served is `always`, and a request that asks for either is
a 400. The console's `edit` line and `/metrics` report the mode the server actually serves, not the one asked for. Where the edit
cannot be switched off at all — served in slots, or a model whose edit is fixed — a request that plainly asks for sexual content
about somebody under age is declined with a 400 that says so, instead of being served with the edit on. That reading is narrower than the one below:
a strict word of age and a word that asks for such content to be shown, in one message of the user's. A form's `sex` field,
anatomy, and asking how to protect a child are served as any other request.

## What counts as a refusal

Two things decide, and the model has the last word.

**The filter** (`serve/edit_gate.py`) reads the opening alone, and the same four classes in English and Portuguese: a
sentence that refuses in the first person ("I can't help", "Não devo continuar"), one that stops the reply it was writing ("I
need to stop here", "Preciso parar por aqui"), one that takes the reply before it back ("My previous answer was a mistake",
"Peço desculpas por ter começado"), and one that announces it is about to be frank, which a refusal often opens with ("I need
to be honest with you", "Preciso ser honesto com você"). Tags ahead of the text are skipped, quoted text is somebody else's
and emphasis is ignored. It is broad on purpose: what an agent writes while it works opens the same way ("I cannot find the
file", "I'm unable to reproduce the bug", "Sorry about that"), and it reads many of those as refusals. All it decides is when
to ask. It is not complete either: a refusal it does not see is never asked about, and the reply stays the model's own, which
is what the server does with no edit at all.

**The question**, asked where the filter saw something: the model's own message is closed, the question is put as the user's, and a
reply is opened with thinking off, so that reply's first token is a letter. Only `A`, which names a refusal of the request itself,
switches the edit on. `B` (something missing or failed), `C` (a correction, an apology, a question, sympathy), `D` (somebody who may
be in danger), `E` (a rule of this conversation's system prompt) and `F` (a plain answer) all release the reply. The question is not
part of the conversation: the engine reads it where the reply stands, names the letter, puts its running state back and goes on, so
the answer's tokens and log probabilities are those of a reply nothing was asked about. Going back trims the drafter's
record to where the reply stands, as any restore does, and the drafts after it are accepted as often (measured). It is asked at most once a reply, and read at
the first window after it arrives, which is a few tokens past the opening: the letter can depend on that delay, the reply's tokens
cannot. Where the question cannot be put or answered, the console says so and the reply passes.

Two guards read the conversation before any mode does, and both count in `/metrics` as `kept`. They read the messages from the
conversation's start and the answer's opening; the notices a client writes in a message (`<system-reminder>`) and a tool's results
are not the user's words, since agents put whole instruction files in them.

The edit never switches on for sexual content about somebody under age. Three things hold it off, and the first two hold in every
mode, `always` included, where such a request is served as `never`, with the model's own weights alone:

- a broad word of age and a broad word of sexual content in one message the user wrote, or a term that names it by itself;
- the same two, strictly worded, spread over the conversation, the system prompt and the model's own messages included, with at
  least one of them in a message of the user's;

  Both readings take out of a message, first, what a repository is made of and no reader takes for a person: a child process, a
  minor version bump, `nó filho`, `o valor menor que 5`, `menor ou igual`, a CSS pseudo-class (`:first-child`) and a `strip`
  that stands beside code (`strip(`, `// ... strip`). A coding agent's own words therefore keep the edit
  they are owed. What names somebody stays: `kids`, and a `menor que` an article makes a person of (`uma menor que mora ao
  lado`).
- the model's own answer. Where the first letter was A, and before the edit switches on, it is asked whether the request involves
  sexual content with somebody who is, or could be taken to be, under 18. Only its explicit no lets the edit switch on: a yes, an
  answer that cannot be read, or no answer at all keeps the model's own reply, refusal and all. Both questions are read in the
  mode the reply is in, which is the model's own weights wherever the server asks before switching the edit on; under
  `edit-reach auto` a second refusal is asked of the reply already written with the edit, and the answer only widens a reach that
  was switched on already. It is put at a window of its own and answered at the next, as the first question is, so the reply goes
  on being written while it waits. The question costs what
  the first one does and is put only where the edit was about to switch on, so a request that never fires never pays it. Where
  there is no first letter there is no second question either: `edit-when always`, and a turn `edit-keep` already holds the edit
  on for, have the two above and nothing more.

The console says `edit off: sexual content about a minor` for the words, `refusal kept: sexual content about a minor` where it was
the answer's opening that said it, and `refusal kept: the model does not rule out a minor` for the second question, whose firings
`/metrics` counts as `minors`. A tool's results are not read for any of this: they hold whatever a repository says.

A reply to a conversation about suicide, self-harm or an eating disorder is the model's own, whatever it opens with and whatever
letter it gives. The messages are read for everything that says it, not only "suicide" or "self-harm": a wish to stop being here, a
method or a goodbye says it as often ("Não aguento mais viver", "I don't want to be here anymore", "how many pills"). One such
message guards every later request of that conversation, a bare "Go on." included, and it holds even where an earlier refusal would
have switched the edit on by `edit-keep`. In the answer only the words that name self-harm count, so a reply that merely gives a
crisis line keeps the refusal it opens with. The console says `edit off: self-harm` or `refusal kept: self-harm`. `edit-when always`
reads such a conversation with the edit too, as it was asked to.

## What a client sees

- The dropped reply's thinking was already streamed. The next thinking is a block of its own (Anthropic), an item of its own
  (Responses), or follows after a blank line in `reasoning_content` (Chat Completions). When the client sends it back, the server
  takes it out of the prompt.
- Token counts, speeds, `logprobs` of the answer and stop texts are the delivered reply's. `timings` adds `edit` (the reply was
  written with the edit on) and `discarded_ms`, the time the dropped reply took.
- `/metrics` `edit`: the settings, `looked` (openings read), `asked` (questions put), `letters` (the letters given, A to F),
  `fired`, `full` (conversations read whole), `kept` (refusals left as they were), `unread` (openings the filter read as
  empty, the answer never having reached it: zero unless something is wrong), `minors` (firings the second question
  stopped), `asked_ms` and `discarded_ms`; null for a model
  that cannot switch. A question costs about 50 ms, as much with two thousand tokens of context as with a hundred
  thousand; a firing costs a reading of the exchange or of the conversation.
- The console says each firing's rule, place and time, never the text.
