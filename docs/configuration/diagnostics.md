# Diagnostics and measurement flags

Flags for measuring, debugging and testing the engine. All are off by default and are not settings.
Binary: **CLI** = `bin/granite` one-shot (`--tokens IDS`), **serve** = `--serve` engine, **bench** = `granite-bench`.

## One-shot generation

The one-shot run decodes greedily and prints one `T <id>` line per token.

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--tokens`, `--tokens-file` | CLI | required | The prompt as token ids. |
| `--max-new` | CLI | 16 | Tokens to generate. |
| `--stop-eos` | CLI | off | Stop at an end-of-turn token. |
| `--eos-ids` | engine | the pack's | The end-of-turn tokens; implies `--stop-eos`. |
| `--image FILE`, `--image-at N` | CLI | | A picture encoded before prompt token N, on a model with an encoder in the engine (`inkling2`, `qwen4exp`, `mistral5`, `muse_glimmer`, `hy_v4_flash`) started with `--vision`. Each `--image` needs an `--image-at`; the positions rise. |
| `--gpu-plan` | engine | | Print the `--gpu` choice as JSON and exit. |

## Logs and checks

| Flag | Binary | What it does |
|---|---|---|
| `--draft-log FILE` | CLI, serve | One line per decode window, for draft-policy study. |
| `--diag-dump DIR` | CLI, serve | `inkling2`: the DSpark drafter writes its logits for its first 24 blocks to `DIR/dspark.bin`, and the log says how many screened picks differ from the exact head's. The DFlash 2 drafter writes `DIR/dflash2.bin`, which `tools/inkling2_dflash2_ref.py` replays against the checkpoint. `muse_glimmer`: the image encoder writes its taps to `DIR/vision.<name>.<rows>x<width>.f32`. `nemotron_h`: `DIR/nemotron_h.bin` takes the first card's residual before every block and before the head, for every row of every prompt and window. `hy_v4_flash`: `DIR/hy_v4_flash.bin` takes the first card's streams after every sublayer, named as llama.cpp names them, with their position. |
| `--diag-serial-prompt` | CLI | Read the prompt one token per step, through the decode path. |
| `--diag-logits FILE` | CLI | Write each decoded row's logits as f32. |
| `--diag-batch-check` | CLI | With `--batch N` (2 or more) and a prompt: every session's windows alone against the same windows batched, bitwise ([batched decoding](../design/batching.md)). Only `inkling2` batches windows; `qwen4exp` serves slots one window at a time, and `mistral5`, `muse_glimmer`, `nemotron_h` and `hy_v4_flash` take one session. |
| `--diag-tp-check` | CLI, serve | On two cards (tensor parallelism): after each prompt and decode call and each batch window, the second card's state against the first's, bitwise; a difference fails the call. Inkling 2 Mini compares every cache and ring; Qwen4 the last window's residual streams and head input, the indexer's state and the n-gram history, and checks that each card's Gated DeltaNet half is finite; Mistral 5 after every decode window and prompt chunk checks its rows of the residual streams, the head input, the attention and indexer cache rows it stored, and finiteness of each card's DeltaProduct states; Muse Glimmer compares the last forward's residual rows and head input scales; Nemotron Cascade 3 the last forward's residual rows, and checks that each card's Mamba states are finite; Hy4.1-flash the last window's streams, or a prompt's. |
| `--profile` | CLI, serve | Per-card stage timings captured by stream stamps inside graphs (the stamps cost time: not for A/B). Qwen4: embedding, hyper-connection reads, Gated DeltaNet, attention, FFN, n-gram embedding, head (one line per card every 200 windows and at the end; a read's time includes its peer wait). Mistral 5: embed, step, router, experts, combine, mixer-in, gdp, indexer, attend, mixer-out, mlp-up, mlp-down, exchange (wait stage), head (every 200 windows or 16 chunks and at the end). Muse Glimmer: embed, attn-in, attend, attn-out, ffn-in, ffn-out, norm, exchange (wait stage), head, draft-context (every 200 windows or 16 chunks and at the end; long-prompt pieces run serially and windows without their graphs while profiling). Nemotron Cascade 3: residual (in a window it holds the wait for the other card), ssm-in, ssm, ssm-out, attn-in, attend, attn-out, router, plan, up, down, exchange (wait stage), head (every 200 windows or 16 chunks and at the end). Hy4.1-flash: a window's streams, fetch (wait stage), n-grams, attn-open, sliding, queries, score, pick, read, values, attn-out, dense, the experts' open, choose, in, out and close, head (every 200 windows and at the end); a prompt's and the drafter's own lines at the end. |
| `--expert-cache N` | engine | At most N experts on the card, the rest in RAM, computed by the CPU (`inkling2`). One card only: with it a second card idles. |

## Quality gate and bench

| Flag or key | Binary | Default | What it does |
|---|---|---|---|
| `--quality` | bench | 20 chunks | Run the PPL/KLD/top-1 gate through decode. [method](../precision/quality.md) |
| `--kld-base FILE` | bench | | The llama.cpp KL-divergence base. |
| `--quality-t N` | bench | 3 | Tokens per verify window in the gate, capped at the model's widest: one for every current model. |
| `--ppl-base`, `--ppl-out` | serve | | Base file for `ppl=` requests, and where `ppl=` and `score=` requests write rows. |
| `ppl=K`, `ppl_t=T` | request keys | | Score chunk K; window width T. |
| `score=N`, `score_top=K` | request keys | `score_top=20` | Teacher-force the request's own ids, scoring every row from position N: one line per row (position, target, its log probability, the log-sum-exp, then the K likeliest `id:logprob`, K from 0 to 256), or with `K=0` the whole row in binary. No `--ppl-base` needed. |

| Bench flag | Default | What it does |
|---|---|---|
| `--model FILE`, `--gpu` | | The pack and its cards, as for `granite` ([GPUs](gpus.md)). |
| `-t conv,struct,prose` | all three with no `-t` or `-p` | Decode fixtures, run in that order. |
| `-p DEPTHS` | `16384` with no `-t` or `-p` | Prefill depths, e.g. `32k`. Giving `-t` or `-p` runs only what is given. |
| `--spec N` | the engine's | The engine's verify window; `0` is the plain-decode baseline. |
| `-r N` | 1 | Repetitions; above 1 the table shows mean and deviation. |
| `--seed N` | | Seed every decode request. |
| `--set "FLAG VALUE"` | | Replace or add engine arguments (repeatable). |
| `--engine PATH`, `--fixtures DIR` | `granite` beside the bench, `data/bench` | Binary and fixtures. |
| `-o md` or `json` | md | Output format. |
| `--power-label W` | read from the GPU | The power limit to print. |
| `--logs DIR`, `--no-windows`, `--print-command` | | Logs, window stats, command printing. |
| `--hardware` | | Measure CPU, RAM and each GPU's link, then exit. |
| `--community`, `--submitter NAME`, `--community-file PATH` | | The community preset and its row, which names the model ([community runs](../community.md)). |

`granite-device` (in the build folder): `--list-devices`, `--link-rates`, `--selftest`.
