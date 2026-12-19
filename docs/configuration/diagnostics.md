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
| `--image FILE`, `--image-at N` | CLI | | A picture encoded before prompt token N. Each `--image` needs an `--image-at`; the positions rise. |
| `--gpu-plan` | engine | | Print the `--gpu` choice as JSON and exit. |

## Logs and checks

| Flag | Binary | What it does |
|---|---|---|
| `--draft-log FILE` | CLI, serve | One line per decode window, for draft-policy study. |
| `--diag-dump DIR` | CLI, serve | The drafter writes its logits for its first 24 blocks to `DIR/dspark.bin`, and the log says how many screened picks differ from the exact head's. |
| `--diag-serial-prompt` | CLI | Read the prompt one token per step, through the decode path. |
| `--diag-logits FILE` | CLI | Write each decoded row's logits as f32. |
| `--diag-batch-check` | CLI | With `--batch N` (2 or more) and a prompt: every session's windows alone against the same windows batched, bitwise ([batched decoding](../design/batching.md)). |
| `--diag-tp-check` | CLI, serve | On two cards (tensor parallelism): after each prompt and decode call and each batch window, the second card's state against the first's, bitwise; a difference fails the call. Inkling 2 Mini compares every cache and ring; Qwen4 the last window's residual streams and head input, the indexer's state and the n-gram history, and each card's Gated DeltaNet half must be finite; Mistral 5 after every decode window and prompt chunk its rows of the residual streams and of the head input and the attention cache rows it stored, and each card's DeltaProduct half must be finite. |
| `--profile` | CLI, serve | Qwen4: each card's time in each stage of the decode windows (embedding, the hyper-connection reads, Gated DeltaNet, attention, FFN, n-gram embedding, head), from stamps the window's streams queue between the stages, so captured graphs keep them; one line a card every 200 windows and at the end, with the reads' median and 99th percentile. A read's time holds its wait for the other card's part. The stamps cost time: not for A/B. Mistral 5: each card's time in each stage of the decode windows and of the prompt chunks (the stream reads, router, experts, latent combine, mixer projections, DeltaProduct, indexer, attention, MLPs, the exchanges with the other card, head); one line a card every 200 windows or 16 chunks and at the end. An exchange's time holds its wait for the other card's part. |
| `--expert-cache N` | engine | At most N experts on the card, the rest in RAM, computed by the CPU. One card only: with it a second card idles. |

## Quality gate and bench

| Flag or key | Binary | Default | What it does |
|---|---|---|---|
| `--quality` | bench | 20 chunks | Run the PPL/KLD/top-1 gate through decode. [method](../precision/quality.md) |
| `--kld-base FILE` | bench | | The llama.cpp KL-divergence base. |
| `--quality-t N` | bench | 3 | Tokens per verify window in the gate, capped at the model's widest: one for Inkling 2 Mini. |
| `--ppl-base`, `--ppl-out` | serve | | Base file for `ppl=` requests, and where `ppl=` and `score=` requests write rows. |
| `ppl=K`, `ppl_t=T` | request keys | | Score chunk K; window width T. |
| `score=N`, `score_top=K` | request keys | `score_top=20` | Teacher-force the request's own ids, scoring every row from position N: one line per row (position, target, its log probability, the log-sum-exp, then the K likeliest `id:logprob`), or with `K=0` the whole row in binary. No `--ppl-base` needed. |

| Bench flag | Default | What it does |
|---|---|---|
| `-t conv,struct,prose` | | Decode fixtures, run in that order. |
| `-p DEPTHS` | `-p 16384` with no `-t` or `-p` | Prefill depths, e.g. `32k`. |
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
