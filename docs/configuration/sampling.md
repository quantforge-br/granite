# Sampling and thinking

A request's sampling fields win. A field it leaves out takes the server option of the same name, then the model file's `sampling`
default, then the engine's. `/props` reports the defaults it knows; fields it leaves out use the engine defaults. An
out-of-range value is a 400 that names the field.

| Field | Type, values | What it does |
| --- | --- | --- |
| `temperature` | number >= 0 | `0` is greedy. Greedy requests stay exact under every other setting. |
| `top_p` | (0, 1] | Keep the smallest set reaching this probability. `1` is off. |
| `top_k` | integer >= 0 | Keep the K likeliest tokens. `0` or `-1` is off. |
| `min_p` | [0, 1] | Drop tokens below `min_p` times the top token's probability. |
| `repetition_penalty` | > 0 | Multiplicative penalty on tokens in the window. `1` is off. |
| `presence_penalty`, `frequency_penalty` | number | Flat, and count-based, penalties. `0` is off. |
| `penalty_last_n` | 0..4096 | Window for the penalties (default 64). |
| `seed` | integer | Fixes the draw. |

Also read: `max_tokens` / `max_completion_tokens` (`0` or a negative number = the rest of the context), `stop`, `logit_bias`,
`reasoning_effort`, `enable_thinking`, `reasoning_budget_tokens` (`0` = no thinking budget). Responses uses `max_output_tokens`,
which must be at least 1. Anthropic's `thinking.budget_tokens` is the same budget.

llama.cpp clients also work: `POST /tokenize` (`content`, `parse_special`) and `/detokenize` (`tokens`) use the model's tokenizer, `/props` reports `chat_template_caps` for the model (tool calls, parallel calls, reasoning effort,
system role, preserve reasoning), `chat_template_kwargs.preserve_reasoning` keeps earlier turns' thinking in the prompt,
`chat_template_kwargs.thinking` (Qwen4's name for `enable_thinking`) wins over `chat_template_kwargs.enable_thinking`, and
`reasoning_budget` is read on the chat endpoint: `0` is thinking off, any negative value is no cap at the highest effort, and N > 0 is an N-token
budget at the level it names (up to 2048 low, up to 8192 medium, else high). When fields disagree, off from any of them wins, then
`chat_template_kwargs.reasoning_effort`, then `reasoning_effort`, then the level a `reasoning_budget` implies, and last the entry's
`reasoning-effort` (unset: the template's default). For the token
cap, `reasoning_budget_tokens` wins over `thinking_budget_tokens`, then `reasoning_budget`, then `thinking.budget_tokens`.

## Prompt progress

A streamed Chat Completions request with `return_progress: true` (llama.cpp's field) gets `prompt_progress` on the chunks sent
while the prompt is read: `{total, cache, processed, time_ms}`. `total` is the prompt's tokens, `cache` the ones taken from the
conversation cache, `processed` the ones read so far including the cache, and `time_ms` the milliseconds spent reading. The overall
progress is `processed / total`, the timed progress `(processed - cache) / (total - cache)`. As in llama.cpp, such a chunk has the
delta `{"role": "assistant", "content": null}`; the last one has `processed` equal to `total`. Without the field, or when it is
`false`, the stream is unchanged; a value that is not a boolean is a 400.

## Logprobs

A request can ask for each generated token's log probability and the likeliest tokens at its place. The engine computes them
on the GPU from the row's full head logits: the natural log of the token's probability under the model's own distribution,
before temperature, penalties, `logit_bias`, top-k/top-p and any grammar mask. The reply's tokens are the same with or without
them, and decode speed stays within a few percent.

- **Chat Completions:** `logprobs: true` and `top_logprobs` (0 to 20). `choices[0].logprobs.content` has one entry per answer
  token, `{token, logprob, bytes, top_logprobs: [{token, logprob, bytes}]}`, likeliest first. Streaming: each chunk carries the
  entries of its tokens.
- **Thinking and tool calls:** granite adds `logprobs.reasoning_content` (the thinking's tokens) and `logprobs.tool_calls`
  (`[{index, content}]`, each call's tokens as the model wrote them, markup included): the least likely token of a call is where
  the model guessed.
- **Responses:** `include: ["message.output_text.logprobs"]` with `top_logprobs` fills `output_text.logprobs` and each
  `response.output_text.delta`; granite adds `logprobs` to reasoning and call items (and to `response.reasoning_text.delta` and
  `response.function_call_arguments.delta`).
- **Anthropic Messages** (a granite extension; the API has no such field): the same `logprobs` and `top_logprobs`. Each
  `content_block_delta` carries `logprobs`, the entries of its tokens; the message, or else `message_delta`, carries the
  `logprobs` object above.
- **Uses:** with `response_format` set to a schema whose field is an `enum`, the `top_logprobs` at the value's first
  token give each label's probability (a classifier); in an agent, a tool call whose least likely token sits far below
  its alternative is one the model was unsure of.
- Tokens the server writes itself (the close of a thinking budget) have none.

## Thinking

- **Budget:** `answer-room` keeps output tokens for the close and the answer by limiting the thinking to the cap minus the reserve. A smaller
  budget (the request's, else the entry's `reasoning-budget-tokens`) still wins. Reserved space does not guarantee a complete answer.
  - `auto` (the default): the reserve is `min(max(512, cap // 4), cap // 2)`. An 8,192-token cap allows 6,144 thinking tokens and keeps
    2,048; a 700-token cap allows 350 and keeps 350. A cap under 32 tokens is left as it is.
  - A whole number `N`: a fixed reserve at any cap, larger or smaller than `auto`'s, so thinking is limited to `cap - N` (`1024` with a
    4,096-token cap leaves 3,072). `0` reserves nothing. An `N` of the cap or more leaves thinking one token.
  - In a config file the value is `"auto"` or a whole number, written `100` or `"100"`; on the command line, `--answer-room auto` or
    `--answer-room 100`. A negative number, `true`, `false` or any other text is refused at start.
  Examples: `"answer-room": "auto"`, `"answer-room": 2048` (think longer at large caps), `"answer-room": 0` (no reserve).
  - A request's explicit budget of 0 or less opts out in every mode.
- **JSON formats:** the model thinks first and the grammar holds the answer after it, on every model. `max_tokens` has to leave room for
  both; `enable_thinking: false` gives the value at once. With `tools` offered the answer is a call or the value.
  On Muse Glimmer with automatic tool choice, a call or a visible `commentary` message rules out a JSON answer in the
  same reply. This holds even when the server closes a later `self` message at the thinking budget.
- **Tool calls:** the grammar starts where the model opens a call, or at the opening the server writes for a forced one (`tool_choice`), and
  holds the call to the tool's name and parameter schema. Parameters may come in any order, optional ones anywhere; one the tool does not
  declare is refused. `strict: true` asks for the same on a server started with `--no-grammar`. A call written inside the thinking is not held.
- **Engines without `--grammar` support** return HTTP 400 for JSON response formats and tools that explicitly request
  `strict: true`. The server checks this before generation or streaming begins. Plain text and non-strict tools still work.
  With `tool_choice: "none"` the server ignores tool constraints and still checks the requested response format.
- **One call at a time:** with `parallel_tool_calls: false` (Chat Completions, Responses) or `disable_parallel_tool_use: true` in Messages'
  `tool_choice`, the server ends the reply after its first call, with the grammar on or off. The reply ends as with any call: `tool_calls`,
  `tool_use` or `completed`. The model writes nothing after that call, so a sentence it would have added there is not in the reply either.
- **The schema in the prompt:** under `json_schema` the system prompt opens with "Your output should be an instance of a JSON object following
  this schema: " and the schema, as [Mistral's API does](https://docs.mistral.ai/inference/conversations/structured-output/custom), ahead of
  the client's own system prompt. The grammar alone does not tell the model of the schema while it thinks, and an answer planned as a
  sentence fits the fields badly. It adds the schema's length to the prompt, and a conversation that turns the format on or off
  reads its prompt again from the start. Two cases are left to the client's prompt: `json_object`, which has no schema, and
  Qwen4 with `tools` offered, where the sentence made it call a tool in 6 of 16 questions that needed none (1 without it).

  Right answers of 48, with fields that carry units, formats and enums the user's message does not name:

  | Model | Grammar alone | Schema stated | Reply tokens |
  | --- | ---: | ---: | ---: |
  | Muse Glimmer | 37 | 47 | 13,918 -> 5,893 |
  | Qwen4 | 34 | 48 | 11,188 -> 2,664 |
  | Inkling | 40 | 46 | 9,726 -> 7,861 |
  | NemoChonk | 35 | 46 | 10,490 -> 4,006 |

## Answer now

A client can end a reply's thinking while it runs: `POST /v1/answer_now` closes the thinking and the reply goes on to its answer
in the same response. The engine finishes the decode window under way, so a few more thinking tokens may arrive first; the close
then follows them, the way the budget closes, and the engine reads only the close, however long the thinking was. It works on
`/v1/chat/completions`, `/v1/messages` and `/v1/responses`, streaming or not, and with `--parallel` slots. A request nobody asks
runs exactly as before.

- **Naming the request:** every chat response carries `X-Request-Id`, the response's own id (`chatcmpl-...`, `msg_...`, `resp_...`,
  also the `id` of a stream's chunks). Send `{"request_id": "<id>"}`. A client that sends `x-client-request-id` with its request can
  use that value instead, before any reply arrives. Or name the session: `{"session_id": "<id>"}` or the request's
  [session header](../running.md#session-affinity) on the call, which picks the session's newest running request.
- **Reply:** `200 {"object": "answer_now", "request_id": "...", "state": "thinking"}`. A request still `queued` or reading its
  `prompt` takes it too, and closes its thinking at its first token.
- **Refusals:** `409` with `error.code` `not_thinking` and `error.state` `answering` or `finished`, or a message naming thinking off;
  `404` with `unknown_request` or `unknown_session`; `400` `no_target` without a request id or session.

```sh
curl -s localhost:8080/v1/answer_now -H 'Content-Type: application/json' -d '{"request_id": "chatcmpl-..."}'
```

The call takes the API key like every `/v1` route. A page on another origin reads `X-Request-Id` through `--cors-origin`.

### Detecting Granite

`/props` (llama.cpp's route, unchanged for its clients) carries one extra key, `granite`: `{"version": "...", "capabilities":
["answer_now", "logprobs", "documents"]}`. A client that finds `granite` there talks to Granite; `"answer_now" in granite.capabilities` says the
endpoint above is served, `"logprobs"` that logprobs come back on all three APIs with the thinking's and tool calls' tokens
([logprobs](#logprobs)), and `"documents"` that messages may carry PDF, Office and text documents ([documents](documents.md)).
`"video"` is added while video input works (image input on, a model that reads video, and FFmpeg found;
[video](../running.md#video)). Later features add their names to the same list.

## Thinking loops

- **Loops:** when one token repeats 256 times inside the thinking, the server closes the thinking and the model answers
  (`thinking-loop-tokens`). Only the thinking is watched. `finish_reason` stays honest.

## The model file's defaults

The model file's GGUF metadata keys `general.sampling.temp`, `top_p`, `top_k`, `min_p`, `penalty_repeat` and `penalty_last_n` are the defaults of
the matching fields. A bad value stops the start. The defaults in effect print on the model's line (`temp=1.0 top_p=0.95 ...`).
