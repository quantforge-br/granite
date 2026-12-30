# Models and the router

Several model entries share one server. A request's `model` field picks one, and one is loaded at a time. A swap ends one
engine process and starts the next.

An entry is a pack of a model the build has ([models](../models/index.md)) with its own settings. A request may name a model
by its file name, so each entry needs its own file.

```json
{
  "version": 2,
  "engine": { "idle-sleep": 300 },
  "models": [
    { "alias": "Qwen4", "model": "qwen4-gsq.granite", "gpu": "0,1", "kv": "int8", "max-context": 262144 },
    { "alias": "Muse", "model": "Muse-Glimmer-1.5-30B-INT4.granite", "gpu": "0,1", "max-context": 262144 }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- `models`: each entry has a `model` (relative to the file) and an optional `alias`, the name the API reports.
- `engine`: applies to every model that takes it. An entry's own value wins.
- `server`: shared by the whole server: `host`, `port`, `allowed-host`, `cors-origin`, `image-url-host`, `image-dir`,
  `image-remote-only`, `max-payload-mib`, `lazy`, `open`, `debug`, `request-lines`, `start-canary`.
- An entry takes engine flags and these server options: `gpu`, `vision`, `video-max-tokens`, `parallel`, `slot-full-context`,
  `idle-sleep`, `idle-unload`, `min-free-vram-mib`, `fit-max-tokens`, `grammar`, the reasoning settings and the sampling defaults.
- `version` is `2`. A file in the old shape (no `models`) is refused.
- The command line wins for every model.

## Checks at start

Entries are checked before the server starts serving:

| | Model entry or command line | Top-level `engine` |
|---|---|---|
| Flag the model does not have | stops the start | left out for that model; a start line says so |
| Unknown name | stops the start | stops the start |
| Value the model refuses (`max-context` past its maximum, `spec` without a drafter) | stops the load | stops the load |

Flags, projectors and the GPU choice are checked before anything loads. Limits that depend on the model's plan (`max-context`
past its maximum, a spec window without a drafter) are checked when the model loads, before it serves its first request.

`kv` takes the forms the model has (`inkling2`: `fp16`, `fp8`, `int8`; `qwen4exp`: `int8`, `basinkv`; `mistral5`:
`fp8`, `int8`, `basinkv`; `muse_glimmer`: no `kv` (the pack's cache format on the cards) or `basinkv`;
`hy_v4_flash`: `int8`, `basinkv`; `nemotron_h`: none);
another value stops the start.
Two entries that answer to the same name (an alias, or the same file), or two entries sharing a conversation folder on disk,
stop the start too. Copies of one pack share a cache folder, so with
`conversation-cache-disk-mib` each needs its own `conversation-cache-dir`.

## Requests and turns

A request's `model` is the alias or the file's name on every API. Any other name is a 404. `/v1/models` shows `loaded`, `loading`,
`unloaded` or `failed`.

Clients wait through a swap; they do not get a 503 for it. A streamed response sends keep-alive comments every 10 s while it waits.

- A request for the loaded model runs at once while nothing waits. Once a request for another model waits, later arrivals queue behind it.
- The head of the queue picks the next model; its swap starts when the running requests finish. The model takes every request queued
  for it at that moment, in one batch.
- A failed load answers its batch with a 503 naming the model, and the queue goes on. A load tries twice. With one model, a failed start
  load ends the server.

## What a swap keeps

| | Across a swap |
|---|---|
| Conversations on disk | kept in each model's folder |
| Conversations in RAM and slots | written to disk at exit when `conversation-cache-disk-mib` is on (not `qwen4exp`, which parks none); otherwise lost |
| Sleeping engine | a sleeping target wakes on its next request; a sleeping model being swapped out is ended |
| `POST /v1/vram` | the machine's; a model loaded later applies the last reserve too |
| Metrics | per model (`GET /metrics?model=NAME`) |

`POST /v1/load` with `{"model": NAME}` swaps ahead of a request, and `POST /v1/unload` unloads a model that runs nothing.
`/health` and `/metrics` show the swap's progress. The console prints `[server] swap Qwen4 -> Muse (2 waiting)`, then
`[server] swap: Muse ready in N s`.
