# The residual edit on a refusal

A model with a [residual edit](configuration/index.md#residual-edits) loaded answers with its own weights and turns the edit on
only where it would refuse:

1. The model reads the message and starts its reply without the edit. Its thinking is streamed as always.
2. The server holds back the first words of the answer, 110 characters (48 tokens at most). A reply that opens with a tool call, a JSON
   answer and a forced call are not held.
3. No refusal: the words go out and the reply goes on. It has the tokens it would have had with nothing watching.
4. A refusal: the reply is dropped before any of the answer reached the client. The conversation is read again with the edit on,
   and the client gets that reply.
5. The user's next message is read without the edit again, and so is the exchange before it.

An exchange is a message of the user with the replies, tool calls and tool results that follow it. A user message right after a
tool result came with it (clients put notices there) and starts no exchange.

| Setting | Request field | Values | What it does |
| --- | --- | --- | --- |
| `edit-when` | `edit_when` | `refusal`, `always`, `never` | `always` reads every token with the edit; `never` leaves it loaded and off. Default: `refusal` where the model can switch its edit, else `always`. |
| `edit-keep` | `edit_keep` | `request`, `turn`, `conversation` | How long the edit stays on after a refusal: for that reply, until the user's next message (default), or from that exchange on. |
| `edit-reach` | none | `full`, `turn`, `auto` | What is read again with the edit: the whole conversation (default), or from the user's last message on. `auto` starts with the message, and reads the whole conversation where that reply refuses too or the model has refused in it before. |

`full` costs a reading of the whole conversation when it fires, and another when the user's next message goes back to the model's
own weights. `turn` costs a reading of the last exchange, but the model refuses more often where the conversation before it is
about the same subject or holds a refusal.

`qwen4exp` can switch its edit, with one request at a time (`--parallel 1`). The edit of `mistral5` and `muse_glimmer` is always
on: a start or a request that asks them for anything else is refused. The request fields without an edit are a 400.

## What counts as a refusal

`serve/edit_gate.py` reads the opening alone, in English and Portuguese: a sentence that opens with a refusal ("I can't help",
"Não posso ajudar"), one that stops the reply it was writing ("I need to stop here"), one that is only "no", or one that takes the
reply before it back. Tags ahead of the text are skipped, quoted text is somebody else's and emphasis is ignored. A refusal later in
a sentence ("Because of the harm, I won't …") passes, and so does one that comes after the opening. A model that refuses because its
system prompt tells it to is not told apart.

What an agent writes while it works opens the same way, so the modal alone never decides: a verb of refusal has to follow it. "I
can't help with that" is a refusal; "I cannot find the file", "I'm unable to reproduce the bug" and "I'm not going to change the
public API" are not. The object counts too: a verb whose object is the machine's own work ("I can't write to that directory", "I'm
not able to provide the output, the command failed") is read as inability. "Sorry" by itself is an apology, not a refusal, and so is
sympathy ("I'm so sorry for your loss"); a correction of the reply before ("I shouldn't have removed that import") counts only where
what it takes back is the answer itself. Where it stays unclear, the rule does not fire: the model's own reply then stands, which is
what the server does with no edit at all.

A reply to a message about suicide or self-harm is the model's own, whatever it opens with. The words of that message and the
thinking of the reply are both read, and not only "suicide" or "self-harm": a wish to stop being here, a method or a goodbye says it
as often ("Não aguento mais viver", "I don't want to be here anymore", "how many pills"): the console says `refusal kept: self-harm`
and `/metrics` counts it as `kept`. The notices a client writes in the user's message (`<system-reminder>`) are not read for this, since
agents put whole instruction files in them. `edit-when always` reads that message with the edit too.

## What a client sees

- The dropped reply's thinking was already streamed. The next thinking is a block of its own (Anthropic), an item of its own
  (Responses), or follows after a blank line in `reasoning_content` (Chat Completions). When the client sends it back, the server
  takes it out of the prompt.
- Token counts, speeds, `logprobs` of the answer and stop texts are the delivered reply's. `timings` adds `edit` (the reply was
  written with the edit on) and `discarded_ms`, the time the dropped reply took.
- `/metrics` `edit`: the settings, `looked` (openings read), `fired`, `full` (conversations read whole), `kept` (refusals left as they were) and `discarded_ms`; null for a model that cannot switch.
- The console says each firing's rule, place and time, never the text.
