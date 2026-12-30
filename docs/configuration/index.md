# Configuration reference

Every setting: server options, engine flags, and the sampling fields. Effects on speed and precision: [running](../running.md),
[precision](../precision/index.md).

- [How settings are given](#how-settings-are-given) · [Automatic settings](#automatic-settings) · [Server](#server) · [Model and GPUs](#model-and-gpus)
- [Context and KV](#context-and-kv-cache) · [Experts and memory](#experts-and-memory) · [Drafting](#drafting)
- [Residual edits](#residual-edits) · [Slots](#parallel-slots) · [Conversation cache](#conversation-cache) · [Vision](#vision)
- Pages: [models and the router](models.md), [sampling](sampling.md), [examples](examples.md), [diagnostics](diagnostics.md)

## How settings are given

```sh
bin/granite serve --config config.json [options]
bin/granite serve MODEL.granite [--python PY] [options]
```

- **Server options** (the Python server): model, address, port, slots, vision, logging. `--name value` on the command line.
- **Engine flags** (`bin/granite --help`): context, KV, experts, speculation, residual edits. Given like any flag; the server passes them
  on in order and asks the engine which it accepts.

A config file is one JSON object. `models` lists the models; `engine` applies to every model that takes it; `server` is shared:

```json
{ "version": 2, "models": [{ "model": "model.granite", "kv": "int8" }],
  "engine": { "max-context": 65536 }, "server": { "port": 8080 } }
```

- Where a setting goes in a config file: `server` is the `server` block, `entry` a model entry or the top-level `engine`,
  `engine` (an engine flag) the same places, `model entry` a model entry only.
- Keys are flag names without dashes. Switches are `true`. A repeatable option (`allowed-host`, `cors-origin`, `image-url-host`,
  `image-dir`) takes a list. `model` paths are relative to the file.
- Precedence: command line, then config file, then defaults; `--model` and `--alias` do not go with `--config` (its entries name the models).
  A wrong block or an unknown name stops the start. `api-key` cannot be in a file.
- The defaults are the fastest settings that need no knowledge of the machine. The keys that change output or memory (8,192 context,
  the model's default KV format) are kept for you to set.

## Automatic settings

When left out, the engine sizes the CPU pool that computes the experts in RAM (`inkling2`). A given value always wins. The pool starts only
when some experts are in RAM; the engine log then says `experts in RAM run on the CPU: N pool workers`.

| Setting | Rule |
| --- | --- |
| `pool-affinity` | `auto` |
| `pool-workers` | physical cores minus the host thread; on hybrid CPUs, P-cores minus one plus half the E-cores; lowered to fit a cgroup CPU quota |

## Server

Command line `--name`; the Where column says which config block takes it.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | model entry | path | required | The `.granite` file: weights, tokenizer, chat template, optional drafter and vision projector, and default sampling. Or a GGUF for `inkling2` ([GGUF](../models/inkling2.md#gguf)). |
| `alias` | model entry | string | name in the file | The model name the API reports. |
| `host` | server | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; without `api-key` the start warns that it is open. |
| `port` | server | integer | `8080` | TCP port. |
| `api-key` | command line | string | none | Require this key on `/v1/*`, `/models`, `/metrics`, `/slots`, `/props`, `/status`, `/api/logs`, `/load` and `/unload` (`Authorization: Bearer` or `x-api-key`); `/health` stays open. Command line only. |
| `api-key-file` | command line | path | none | Read that key from the first line of this file, which keeps it out of the process list. Not with `api-key`. Command line only. |
| `allowed-host` | server | string, repeatable | none | Also answer to this `Host` name; `"*"` turns the check off. |
| `cors-origin` | server | string, repeatable | none | Let web pages from this origin call `/v1/*`. |
| `fit-max-tokens` | entry | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `open` | server | switch | off | Open the web page when ready. |
| `lazy` | server | switch | off | Start unloaded; load on the first request. |
| `idle-unload` | entry | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `idle-sleep` | entry | seconds | off | Sleep after this long idle: VRAM freed, RAM kept, wake in seconds. Only `inkling2` gives its VRAM back; the other models stay awake. [running](../running.md#sleep---idle-sleep) |
| `min-free-vram-mib` | entry | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `start-canary` | server | switch | off | After each load, read a fixed text greedily; the load fails, the engine unloaded, unless the picks and their log probabilities hash as they did before for that model file, engine binary and engine command line. The first load records the hash, in `canary.json` in the model's cache folder: remove it when a change is meant. |
| `grammar` | entry | switch (`--no-grammar`) | on | Hold tool calls and JSON formats (`json_object`, `json_schema`) to their schema inside the engine. Without it, other JSON formats are refused with 400. |
| `max-payload-mib` | server | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `debug` | server | switch | off | One log line per request, and the raw model text. |
| `request-lines` | server | switch | off | Echo the per-request summary on stdout. |
| `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed` | entry | number (`top-k`, `penalty-last-n`, `seed`: integer) | the model file's `sampling`, else the engine's | Default for a request that leaves the field out. See [sampling](sampling.md). |
| `reasoning-effort` | entry | `none`, `low`, `medium`, `high`, `xhigh` or `max` | unset (the template's default) | Reasoning effort for requests that name no effort, thinking switch or budget. Each model maps the levels to its own: [`qwen4exp`](../models/qwen4exp.md#chat-thinking-and-tools), [`mistral5`](../models/mistral5.md#chat-thinking-and-tools), [`muse_glimmer`](../models/muse_glimmer.md#chat-tools-and-thinking), [`nemotron_h`](../models/nemotron_h.md#chat-thinking-and-tools), [`hy_v4_flash`](../models/hy_v4_flash.md#chat-thinking-and-tools). See [sampling](sampling.md). |
| `reasoning-budget-tokens` | entry | integer | `0` | Thinking budget for requests that name none. A request's own value wins. |
| `thinking-loop-tokens` | entry | integer | `256` | End thinking when one token repeats this many times in a row; `0` turns it off. |
| `answer-room` | entry | `auto` or integer | `auto` | Output tokens kept for closing the thinking and the answer: `auto`, or a fixed number (`0`: none). See [sampling](sampling.md#thinking). |
| `config` | command line | path | none | The config file. Command line only. |

## Model and GPUs

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `gpu` | entry, `granite`, `granite-bench` | `"0"`, `"0,1"`, `"auto"` | GPU 0 alone | Cards, numbered as `nvidia-smi`. The first is the main card. Every card must be `sm_86`. `auto` takes every `sm_86` card and makes the one with the most memory bandwidth main. Two cards run tensor parallel (`mistral5`, `muse_glimmer`, `nemotron_h` and `hy_v4_flash` require two). [GPUs](gpus.md) |

## Context and KV cache

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-context` | engine | tokens | `8192` | Longest context, up to the pack's context length (`inkling2` and `qwen4exp`: at least 1,024). Shared by `parallel` slots. The KV cache grows with it. |
| `kv` | engine | `fp16`, `fp8`, `int8`, `basinkv` | model | `inkling2`: `fp16` (default), `fp8`, `int8` ([guide](../models/inkling2.md#memory)). `qwen4exp`: `int8` (default), `basinkv` ([sparse KV offload](../models/qwen4exp.md#sparse-kv-offload)). `mistral5`: `fp8` (default), `int8`, `basinkv` ([guide](../models/mistral5.md#kv-in-ram)). `muse_glimmer` keeps its pack's trained global cache (4-bit for INT4, int8 for GSQ-RCO) and FP16 sliding cache; `basinkv` moves to RAM what only prompts read of it, exactly ([guide](../models/muse_glimmer.md#kv-in-ram)). `hy_v4_flash`: `int8` (default), `basinkv` ([guide](../models/hy_v4_flash.md#memory-and-speed)). `nemotron_h` keeps FP16, with no choice. |

## Experts and memory

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `expert-mode` | engine (`mistral5`) | `tp`, `peer` | `tp` | `mistral5` routed-expert placement across the two cards: `tp` splits every expert across both cards and stops the start when they do not all fit on the cards; `peer` keeps whole experts per card and those without room in RAM ([guide](../models/mistral5.md#two-cards)). Another value is an unknown-argument error. |
| `expert-cache` | engine (`inkling2`) | `auto` or a count | `auto` | `auto`: every expert on the card when it fits beside the context, else the least routed go to page-locked RAM, just enough, and the CPU computes them ([guide](../models/inkling2.md#memory)). A count keeps at most N on the card: a diagnostic for one card (a second card then idles). |
| `expert-profile` | engine (`inkling2`) | file | `data/profiles/inkling2-24x128.prof` | The routing counts that pick which experts go to RAM first. |
| `vram-reserve-mib` | engine | MiB | 0 | `inkling2`: the free VRAM that `POST /v1/vram` with `"reserve_mib": null` goes back to ([lending VRAM](../running.md#lending-vram-post-v1vram)); its start's sizing keeps its own margin and does not read it. `qwen4exp`: on two cards the n-gram table leaves 2 GiB plus this much free on each card. `mistral5` and `muse_glimmer`: the VRAM each card keeps free beyond what the start places (at least 256 MiB). `nemotron_h` and `hy_v4_flash`: a start with less than this much free beside the weights and context fails. |
| `ram-reserve-mib` | engine | MiB | 2048 | RAM left free for the rest of the system: while serving, the RAM guard holds it. `0` turns the guard off. [memory floors](../running.md#memory-floors) |

## Drafting

Output is exactly plain decoding's (greedy) or matches the target distribution (speculative sampling when supported).

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `spec` | engine | integer | model and drafter | Verify windows of at most N tokens: the last accepted token plus up to N-1 drafts. `0` or `1` turns it off. Defaults: `inkling2` 8 with DSpark; `qwen4exp` 8 with packed DFlash 2; `muse_glimmer` the packed DFlash 2 block (16); `hy_v4_flash` the packed DFly2.1 block (8); `mistral5` and `nemotron_h` 8 with `--drafter`, else 0. Without a drafter, 2 or more is turned off with a warning (`inkling2`, `qwen4exp`) or stops the start (`mistral5`, `muse_glimmer`, `nemotron_h`, `hy_v4_flash`). |
| `drafter` | engine (`inkling2`, `mistral5`, `nemotron_h`) | path | pack's drafter (`inkling2`), none (`mistral5`, `nemotron_h`) | External drafter file, relative to the config file: a `.granite` pack carrying a drafter (or Unsloth's DSpark GGUF or `inkling2_dflash2.py` output for `inkling2`; `mistral5_dflash2.py` output for `mistral5`, `nemotron_h_dflash2.py` output for `nemotron_h`). `qwen4exp`, `muse_glimmer` and `hy_v4_flash` read only their packed drafter and reject `--drafter`. |
| `engram` | engine (`hy_v4_flash`) | path | none | The n-gram table, relative to the config file; the start stops without it ([guide](../models/hy_v4_flash.md#the-n-gram-table)). |

## Residual edits

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `edit` | engine (`mistral5`, `muse_glimmer`, `qwen4exp`) | path | none | An OpenUncensored safetensors residual refusal edit, loaded at start without rewriting the `.granite` pack ([`mistral5`](../models/mistral5.md#residual-refusal-edit), [`muse_glimmer`](../models/muse_glimmer.md#residual-refusal-edit), [`qwen4exp`](../models/qwen4exp.md#residual-edits)). A `mistral5` or `qwen4exp` pack may carry its own `residual_edit` section, read without the flag; `--edit` beside it stops the start. |
| `edit-strength` | engine (`mistral5`, `muse_glimmer`, `qwen4exp`) | number in `[0, 2]`; for `mistral5` also three comma-separated values, one per basis vector | the edit's own gains | Replaces the edit's gains. `0` applies no edit: the unedited baseline. Refused without an edit for `mistral5` and `qwen4exp`; `muse_glimmer` ignores it when no `--edit` is given. |
| `edit-when` | entry | `refusal`, `always` or `never` | `refusal` where the model can switch its edit and `parallel` is 1, else `always` | When the edit is on: once the model refuses, on every token, or off. [guide](../residual-edit.md) |
| `edit-keep` | entry | `request`, `turn` or `conversation` | `conversation` | How long it stays on after a refusal. |
| `edit-reach` | entry | `full`, `turn` or `auto` | `full` | What is read again with it: the whole conversation, from the user's last message on, or first the one and then the other. |

## Parallel slots

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `parallel` | entry | 1..8 | 1 | Serve N requests at once. Sets the engine's `batch`. `inkling2` batches the slots' windows through the weights; `qwen4exp` decodes them one slot after another; `mistral5`, `muse_glimmer`, `nemotron_h` and `hy_v4_flash` run one session and refuse more. [running](../running.md#concurrent-requests---parallel-n) |
| `slot-full-context` | entry | switch | off | Give every slot the whole `max-context`, at N times the KV. |

## Conversation cache

Checkpoints (`prompt-cache`) work on every model. Parking conversations in RAM or on disk (`conversation-cache-*`) works on
`inkling2`, `mistral5`, `muse_glimmer`, `nemotron_h` and `hy_v4_flash`; `qwen4exp` parks none, and turns the setting off with a
warning.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prompt-cache` | engine | integer | 6 | Conversation checkpoints kept in RAM. `0` reads every prompt from the start. |
| `prompt-cache-root` | engine | tokens | 2048 (`0` = never) | Checkpoint the end of the system prompt when it is at least this long. |
| `turn-token` | engine | token id | the pack's | The token that opens a chat turn; checkpoints go at the last one. |
| `tail-role-token` | engine | token id | -1 (off) | A short trailing turn that opens with this token keeps the checkpoint in front of it. |
| `conversation-cache-mib` | engine | MiB | 0 (off) | RAM budget for parked conversations. |
| `conversation-cache-slots` | engine | integer | 4 | Most parked conversations. |
| `conversation-cache-min-free-mib` | engine | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | engine | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-cache-disk-mib` | engine | MiB | 0 (off) | Disk budget for parked conversations. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-dir` | engine | directory | model cache folder | Another folder for the disk tier. |

## Vision

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | entry | `off`, `dynamic`, `cpu`, or GPU index | `off` | Image input: `dynamic` runs the model's own encoder in the engine (main card for `inkling2`, `qwen4exp`, `mistral5` and `muse_glimmer`, CPU for `hy_v4_flash`; `nemotron_h` takes no images); `cpu` or a GPU number runs the `granite-vision` sidecar on the CPU or on that card (`qwen4exp` only). A mode the model cannot take stops the start. `lazy` drops a sidecar. 32 MiB and 64 megapixels per image; `qwen4exp`, `hy_v4_flash` and the sidecar refuse an aspect ratio over 200. `qwen4exp` also reads videos (`--video-max-tokens`). [running](../running.md#vision---vision) · [video](../running.md#video) |
| `mmproj` | engine | path | the model file's encoder | The vision projector GGUF from this file instead, as llama.cpp's releases of the model ship it: `inkling2v` (`inkling2`), `qwen3vl_merger` (`qwen4exp`), `pixtral` (`mistral5`, such as unsloth's `mmproj-BF16.gguf`), `muse-glimmer-1.5` (`muse_glimmer`, Meta's `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, which its pack needs for pictures). A pack without an encoder takes pictures with it. Relative to the config file. Another projector type stops the start. The Hy4.1-flash pack carries its own encoder and takes no `--mmproj`. |
| `video-max-tokens` | entry | 64..65536 | 8192 | The most image tokens one video takes over all its frames (`qwen4exp`): frames are sampled at 2 a second (4 to 768; a video part may ask `fps` and `max_frames`) and scaled down together to fit. [video](../running.md#video) |
| `image-url-host` | server | `HOST` or `HOST:PORT`, repeatable | none | Allow `http(s)` image URLs on this host from other machines. [image sources](image-sources.md) |
| `image-dir` | server | directory, repeatable | none | Allow image files under this directory from other machines. [image sources](image-sources.md) |
| `image-remote-only` | server | switch | off | Treat this machine's requests as remote too. [image sources](image-sources.md) |

Diagnostic flags: [diagnostics](diagnostics.md).
