# Persistent serving

`Runtime` (`state.hpp`) holds what every model shares: the input, the conversation chain, the slots. `Request`
(`request.hpp`) runs one request's phases in order. The session server (`session_engine.cpp`) derives both, as
`SessionRuntime` and `SessionRequest`, and serves every model through its `ModelSession`; a model adds no serving code.
`Request::decode_loop` (`decode_loop.hpp`) is a template over the request class, so a window pays no indirect call on
the request. `Flow::next` returns to command dispatch; `Flow::error` ends serving; `Flow::quit` runs shutdown.

| Concern | Implementation |
| --- | --- |
| Lifecycle and shutdown | `runtime.cpp` |
| Command dispatch and scheduling | `commands.cpp` |
| Input framing, tokenization and watchdog | `protocol.cpp` |
| Request order | `request.cpp` |
| Request keys, token ids and grammar | `request_parse.cpp` |
| Prompt checks once its images are placed, and the quality gate's start | `request_image.cpp` |
| Which source holds the prompt's start, and the model's own pieces for the same bytes | `request_restore.cpp`, `prefix_anchor.hpp` |
| Prompts held by handle and what each slot holds of them | `prompt_handles.cpp` |
| Where a prompt's read stops for a checkpoint, and where its first window starts | `prompt_parts.hpp` |
| Sampling setup, turn and root parts | `request_prefill.cpp` |
| The window's order | `decode_loop.hpp`, `reply_rows.hpp` |
| How a round's windows share a batch's rows | `batch_plan.hpp` |
| The log probability fields of a sent pick | `logprobs.hpp` |
| Completion, slot admission and reports | `request_finish.cpp` |
| The session server every model runs on | `session_engine.cpp` |
| The console's figures once the server sends `STATS` (XSLOT, XMAP, INFO cards=) | `console_stats.hpp`, `commands.cpp` |

The protocol text and error paths are shared contracts with the Python server and the benchmark client. A structural
change preserves those contracts and is checked against a frozen engine with fixed expert placement, including batch
slots, cancellation and conversation restoration.
