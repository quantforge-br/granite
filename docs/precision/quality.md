# How quality is measured

granite scores a model against a full-precision reference on the same text, through the decode path that generates tokens. The
[precision page](index.md) has the numbers.

## The gate

`granite-bench --quality` runs the gate. With `--logs DIR` it keeps the scored rows in `DIR/rows.tsv`;
`tools/ppl_gate.py --report` summarizes such a file and `tools/ppl_gate.py --diff` compares two row by row.

- **Text:** wikitext-2 in 512-token chunks. The first 256 tokens of each chunk are prefilled.
- **Scored rows:** 256 to 510, through the decode path in verify windows of `--quality-t` tokens (default 3), capped at the
  widest window the model scores: every model in the build scores one token a window. The window tokens are the reference text, so the
  drafter's output is not used.
- **Reference:** a llama.cpp KL-divergence base file (`--kl-divergence-base`).
- **KLD** is KL(base || test) over the full vocabulary, from the fp32 log-softmax, summed in double. Base terms at log-probability -16 or
  below are skipped, a tiny underestimate.
- **Reported:** PPL, mean KLD (the tables also give median and p99) and top-1 agreement.
- **Length:** 20 chunks for a quick check. A change to numerics needs 100.
- **Coverage:** the 256-token prefill halves run the prompt path for that length (Inkling 2 Mini's NVFP4 experts through
  tiled fp16 tensor cores, its Q8_0 experts and any experts spilled to RAM through MMQ).
- **Determinism:** two runs of one build match row for row, with the placement pinned (see [greedy identity](#greedy-identity)).

## The BF16 reference

A gate score is against the original model in BF16:

| Model | Base | Base PPL |
| --- | --- | --- |
| Inkling 2 Mini | the official release with its experts dequantized to BF16 (no BF16 checkpoint exists; the release ships NVFP4 and MXFP8 experts): a BF16 GGUF from `convert_hf_to_gguf --outtype bf16` (llama.cpp 29b52d398), through `llama-perplexity`, wikitext-2, 100 chunks of 512, `-b 8192 -ub 8192`; `inkling2-bf16-base.kld`. Not comparable with a true BF16 base | 7.0714 (upstream's) |
| Qwen4-35B-A3B | the official release (`Qwen/Qwen4-35B-A3B`, revision `849378c8`): a BF16 GGUF from `convert_hf_to_gguf --outtype bf16 --no-nextn` (llama.cpp 18e1bd7e5), through `llama-perplexity`, a base a corpus: 24 windows of 1,024 tokens each of English, Brazilian Portuguese, Go and Python, `-c 1024 -b 1024 -ub 1024` ([results](qwen4exp.md#against-the-bf16-release)) | 2.4228, 4.5638, 1.7826, 2.0292 |
| Muse Glimmer 1.5 30B | the official release (`meta-models/Muse-Glimmer-1.5-30B`, revision `4bc2b405`): a BF16 GGUF from `convert_hf_to_gguf --outtype bf16` (llama.cpp 18e1bd7e5), through `llama-perplexity` on the CPU, one base of windows of 1,024 tokens: 16 each of English, Brazilian Portuguese and Go, 48 of Python and 24 agent conversations, `-c 1024 -b 6144 -ub 6144` ([results](muse_glimmer.md#against-bf16)) | 5.342, 5.148, 2.110, 2.545; 2.701 over the assistant's tokens |
| Nemotron Cascade 3 30B A3B | the BF16 GGUF of the release (bartowski's), through the same `llama-perplexity` on the CPU: 12 windows of 1,024 tokens each of English, Brazilian Portuguese, Go and Python, and 24 agent conversations, `-c 1024 -b 12288 -ub 12288` ([results](nemotron_h.md#against-bf16)) | 6.816, 6.524, 2.681, 3.566; at least 3.721 over the assistant's tokens |
| Hy4.1-flash | a public base, `hy41flash-bf16-base.kld` of the [basalt-kld](https://huggingface.co/datasets/jabbatheduck/basalt-kld) dataset: a BF16 GGUF through `llama-perplexity` (a build of llama.cpp based on 3a4d30417), WikiText-2, 100 chunks of 512, `-c 512 -b 2048 -ub 2048` ([results](hy_v4_flash.md#against-bf16)) | 32.7118 (the dataset's; the file gives 31.7396) |

NemoChonk Nano 95B A7B has no BF16 base here: it is checked against stored log probabilities of its release, with a tool
of its own ([precision](mistral5.md#against-the-release)). Muse Glimmer 1.5 30B is also checked against its 4-bit
checkpoint in exact arithmetic ([precision](muse_glimmer.md#validation)).

A base file stores no log probability more than 16 nats under the largest logit, so the base PPL granite reads from it is
a little under llama.cpp's own when a target token falls below that, and a pack's loss over it a little too large. Take the
base PPL from llama.cpp's log: its running perplexity gives every window's own, and what a window misses belongs to its rows
whose token stands at the floor. The KLD and the difference between two packs are not affected.

The upstream bases are published as the [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) dataset on
Hugging Face, with checksums: pass one to `granite-bench --quality --kld-base FILE` to score a build or a self-converted pack.

A quantized base is not a reference. llama.cpp's Q8_0 GGUF adds its own rounding, so every pack reads 0.003 to 0.010 KLD higher against a
Q8_0 base than against BF16.

Numerics changes: report PPL, mean KLD and top-1 next to the previous build. Bitwise-neutral changes: show greedy identity.

## Greedy identity

Pin the placement first where experts can move between the CPU and the card (Inkling 2 Mini), or they will round
differently: every expert on the card, or a static spill (a fixed `--expert-cache N`, or a context of at most 32,768;
[guide](../models/inkling2.md#memory)).

Two builds: `python3 tools/greedy_identity.py REF_BIN NEW_BIN --model MODEL.granite [-- ENGINE ARGS...]` runs the bench
fixtures greedy through each and prints `GREEDY IDENTICAL` or the first difference. A drafter that is a file of its own
(`mistral5`, `nemotron_h`) drafts only with `--drafter FILE` among the engine's arguments.

Drafting on and off, token by token: one engine session per configuration over `--serve`, with the model's cards
(`--gpu 0,1` for `mistral5`, `muse_glimmer`, `nemotron_h` and `hy_v4_flash`, which need two):

```sh
bin/granite --serve --model MODEL.granite {--spec 0 | --spec 8} --gpu 0 --max-context 8192
```

After `READY`, `GEN 256 temperature=0 ID,ID,...` on stdin returns `T ID` lines and ends with `DONE`; `QUIT` ends the session.
Compare per position.

Gate rows of two builds: run `granite-bench --quality --logs DIR` with each, then
`python3 tools/ppl_gate.py --diff DIR1/rows.tsv DIR2/rows.tsv`.

## Long copies

The gate puts the right token before every row, and its windows are short: it does not see a copy that leaves its source,
nor what a cache format costs far back. `tools/long_copy.py` lets the model write. Made-up code files stand in a long text,
and a greedy request in the model's chat template asks for each again, word for word. Half of them stand there in two
revisions that differ in single digits.

```sh
python3 tools/long_copy.py --model MODEL.granite --text CORPUS.txt --out DIR --context 32768,131072 -- --gpu 0,1 --spec 8
python3 tools/long_copy.py --diff DIR1/rows.jsonl DIR2/rows.jsonl
```

- **Text:** any that does not repeat and is at least as long as the largest context. The same text and numbers give the same
  prompts, so two builds or two cache formats answer equal requests.
- **Reported:** passages without a wrong token, first wrong tokens per 100 written, the edit similarity, and the NLL a token
  before the first wrong one, which moves before the copies break.
- **When:** a change to what the cache keeps (its format, its scales, what stays on the cards), beside the KLD.

## Reproduce the reference

A base is the model's BF16 GGUF through `llama-perplexity`, with the llama.cpp commit and flags its row in
[the table](#the-bf16-reference) names:

```sh
llama-perplexity -m MODEL-BF16-00001-of-0000N.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base MODEL-bf16-base.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99
```

Score a pack against it with the same command and `-m PACK.gguf --kl-divergence` added.
