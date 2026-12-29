# Qwen4-35B-A3B

Qwen's Qwen4-35B-A3B (architecture id `qwen4exp`), built with `-DGRANITE_MODELS=qwen4exp` or `all`
([building](../building.md#models-in-the-build)). One card or two in tensor parallel, the pack's DFlash 2 drafter on the
first card, the prompt read in chunks of 2,048 rows. Two packs run: [GSQ-RCO IQ3_S](#gsq-rco-iq3_s) and
[AutoRound W4G32](#autoround-w4g32), which differ in the routed experts alone. Experts in another format, or int4 in
some layers and not in others, stop the start. What granite supports: [models](index.md).

## Pack

Both packs start from Basalt's `Qwen4-35B-A3B-NVFP4.basalt`
([jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)), whose own NVFP4 experts the engine
does not run. Sections:

| Section | GiB | Form |
| --- | ---: | --- |
| `experts` | 12.2 or 16.9 | routed experts, 256 a layer: mixed IQ types, or int4 in groups of 32 |
| `gguf` | 20.8 | the Q8_0 n-gram table (160 M rows) and the Q8_0 token embedding |
| `dense_i8` | 1.3 | attention, delta-net, shared-expert and indexer projections, int8 rows with FP32 row scales |
| `head_i8` | 0.5 | output head, int8 rows |
| `hc_fp8` | 0.3 | hyper-connection low-rank matrices, E4M3 with BF16 row scales |
| `dense` | 0.1 | norms, gates, router and small matrices, BF16 and F32 |
| `dflash2`, `mtp/*` | 0.8 | the DFlash 2 drafter ([drafting](#drafting)) and the MTP drafter (not run) |
| `vision/*` | 0.9 | vision encoder (Qwen3-VL tower and merger) for the engine or the sidecar |

### GSQ-RCO IQ3_S

Build a hybrid pack using the original [ISTA-DASLab IQ3_S experts and Q8_0 n-gram table](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
and the Basalt file above. Use Python 3.11 or newer. The converter checks the SHA-256 of each source before writing.
Supply the standalone table from the repository's `ngram/` directory as the last input.

```sh
python3 tools/convert/gsq_pack.py --base Qwen4-35B-A3B-NVFP4.basalt \
    --gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --ngram ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --out gsq.granite
python3 tools/model_file.py verify gsq.granite
```

Allow 36.9 GiB of disk for the pack. The dense trunk, embedding, int8 head, tokenizer and DFlash 2
come from Basalt. MTP stays unused. The two-card path has been tested with
`--max-context 524288` including output. See [precision and validation](../precision/qwen4exp.md).

The 20.27 GiB Q8_0 n-gram table has one copy. After allocating weights, prompt buffers and sessions,
Granite places equal numbers of rows on the two cards. Each GPU can read either range over the peer
link or directly from its own memory. The remaining rows occupy page-locked RAM. The load log gives
the split in GiB per card and in RAM. On a single card the entire table stays in RAM.

The smaller free VRAM budget determines the split. The loader sets aside 2 GiB per card for staging,
graphs and runtime allocations, in addition to any explicit VRAM reserve. If either allocation no
longer fits, it releases the pair and retries with less VRAM. With no room, the whole table uses RAM.
The split stays fixed until the next load. Neither the row format nor the requested context changes.

Each layer records its gate/up type, down type and byte stride. TP2 splits every routed expert across
the two cards along its 512-wide intermediate dimension. Both prefill and decode use that layer's layout.
The decode kernels are the model's own (`src/models/qwen4exp/kernels/gsq_moe_*.cu`): gate and up rows in
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, down rows in IQ2_S, IQ3_XXS or IQ3_S, at widths 256 and 512.
Each warp computes four down rows, eight lanes each.

The router's launch also plans the window for either pack's kernels
([expert_plan.hpp](../../include/granite/models/qwen4exp/kernels/expert_plan.hpp)): one 16-byte record for each expert,
its blob with its first entry and their number, so a block learns in one load which weights to ask for.

### AutoRound W4G32

The GSQ-RCO pack with its routed experts replaced by those of
[quant-mind/Qwen4-35B-A3B-AutoRound-W4G32](https://huggingface.co/quant-mind/Qwen4-35B-A3B-AutoRound-W4G32): int4,
symmetric, an fp16 scale of either sign for every 32 inputs. The repository holds experts only, so the rest of the pack
is the GSQ-RCO pack's, byte for byte. Its MTP experts are left out.

```sh
python3 tools/convert/gptq_pack.py --pack gsq.granite --checkpoint Qwen4-35B-A3B-AutoRound-W4G32/experts \
    --name Qwen4-35B-A3B-AutoRound-W4G32 --out w4g32.granite
python3 tools/model_file.py verify w4g32.granite
```

Allow 41.6 GiB of disk. Codes and scales move into Q4_0 blocks unchanged, so nothing is rounded. The converter reads
GPTQ's own packing and AutoRound's `auto_round:auto_gptq`, without act-order. A checkpoint that also quantizes
`lm_head` gives the pack a `head_i4` section (0.27 GiB) in place of `head_i8`; one with part of a head is refused.

At load each card arranges its rows in place in tiles of 16 rows by 64 inputs, 576 bytes, scales beside codes. The
kernels (`src/models/qwen4exp/kernels/w4_experts*.cu`) take int8 products of those tiles on the tensor cores. A decode
window makes two launches: gate and up with the activation between them, then down. A prompt chunk sorts its (row,
expert) pairs by expert and runs the two products over blocks of them, the weights' group scales folded into int8 codes
under one scale a row, leaves each pair's output as int8 codes with an fp16 scale every 16 columns, then adds each row's
parts in one order, so a row's bits do not depend on its neighbours. Quality and speed against the GSQ-RCO pack:
[precision](../precision/qwen4exp.md#int4-experts-in-groups-of-32) and [speed](#speed).

### Residual edits

A residual edit is a weight edit `W' = W - s B B^T W` on the output side of a layer's writers (OpenUncensored's
`edit.safetensors`), its mixer's output projection and both down projections sharing one basis B (2048 x 2) and one
scale s. The engine applies the edit where the write enters the streams: the hyper-connection read that folds a listed
layer's mixer or FFN output first maps it to `y - s (y B) B^T`, after both cards' parts are added, in FP32, on the decode
and the prompt paths alike. That is the edited weights' output without rounding them again, the same bits on every
card.

The optional `--edit FILE` flag loads that safetensors file at start, over either pack (the GSQ-RCO IQ3_S pack carries no
residual edit; the AutoRound W4G32 pack carries none either), without rewriting the `.granite` file or its weights. The
file is the OpenUncensored one: F32 `<weight>.B` of shape [2048, 2] and `<weight>.s` of shape [1] for each writer of a
layer, the basis row-interleaved by feature and the mixer named for the layer's kind (`linear_attn.out_proj.weight` on
a Gated DeltaNet layer, `self_attn.o_proj.weight` on a QSA layer). The bases are copied to both cards into the same
16-byte aligned layout as a section. `--edit-strength S` replaces every layer's scale with S, a number in `[0, 2]`; S = 0
disables the edit (no edit pointers, the unedited baseline); without the flag the file's own scale applies. A file whose
writers disagree, whose basis is not orthonormal or not finite, or that edits another weight or an out-of-range layer
stops the start with a message. A pack that carries its own `residual_edit` section applies it, and `--edit` or
`--edit-strength` beside it is refused: the two entries never combine.

By default the edit is on only where the model refuses ([guide](../residual-edit.md)); `--edit-when always` reads every token with
it. The decode windows are captured with the edit and without it, about 100 MiB more on each card once both are in use.

```sh
bin/granite --serve \
  --model /models/Qwen4-35B-A3B-AutoRound-W4G32-Q8PLE.granite \
  --edit /models/OpenUncensored/Qwen4-35B-A3B-Uncensored/edit.safetensors \
  --edit-strength 1.0 --gpu 1,0 --kv int8 --spec 8 --max-context 524288
```

Alternatively, `tools/convert/residual_edit.py --pack IN.granite --edit EDIT.safetensors --out OUT.granite` writes a pack
that carries the edit as section `residual_edit` (each listed layer's B) and `meta.residual_edit` (its scale), with the
same bytes and the same validation, so both entries give the same output. The converter and the runtime loader refuse
writers of one layer with different edits; both refuse an edit of layer 0, whose FFN output the n-gram embedding's step
folds.

The engine does not hash a pack when it loads it. `python3 tools/model_file.py verify FILE.granite` reads every section
and checks it against the SHA-256 in the file's table.

## Architecture

40 layers: 30 Gated DeltaNet layers and 10 sparse-attention (QSA) layers, each QSA layer's lightning indexer picking the
blocks of the int8 cache a query reads. Four hyper-connection streams carry the residual; a layer reads them through a
low-rank mix and writes back with a gate. Layer 1 adds an n-gram embedding: sixteen rows of the table (eight for the
bigram, eight for the trigram), hashed from the token and its two predecessors. 256 routed experts, top 8, and a gated
shared expert; vocabulary 248,320.

## Memory

With AutoRound W4G32 the weights take 20.1 GiB of a single card, drafter included, and the whole n-gram table stays in
RAM (20.3 GiB, page-locked), read by the card through its mapping, 16 rows a token. On two cards they take 10.8 and
10.3 GiB. There a 524,288-token context leaves room for 6.0 GiB of the table on each card and 8.3 GiB stay in RAM; the
GSQ-RCO pack, 2.3 GiB smaller a card, places 8.5 GiB on each and 3.3 GiB in RAM. `--max-context` defaults to 8,192. The
drafter takes 0.5 GiB of weights and its session's rings and scratch on the first card. The loader sizes the
[prompt path](#prompts) for the number of cards, context and drafter and reports the reservation separately for each
device.

## Sparse KV offload

The default `--kv int8` keeps K and V on the GPU. With `--kv basinkv` each GPU keeps a prefix of up to
65,536 tokens (at most half the context) per sparse layer and backs the rest with pinned RAM. Granite's native CUDA implementation
of [BasinKV](https://github.com/zellige-ai/basinkv) preserves the INT8 rows, FP16 scales, QSA selections
and attention order. Both modes use the same pack. No disk paging or Python extension is involved.

A window entirely in the prefix addresses GPU memory directly and has its own CUDA graph. An append
across the boundary routes each row to its tier. For the suffix, four CLOCK banks share 131,072
four-token slots across ten sparse layers per session and card. The page number modulo four selects
the bank. All pages of one layer through 524,288 tokens fit even for disjoint selections. The GPU
protects hits, assigns slots and fetches missing pages over PCIe before attention. Rewriting any part
of a suffix page invalidates its slot, including after a speculative rejection.

| At 524,288 tokens | One GPU | Two GPUs, per GPU |
|---|---:|---:|
| Resident INT8 K/V | 5,280 MiB | 2,640 MiB |
| BasinKV device cache including maps | 1,194.03 MiB | 600.03 MiB |
| BasinKV pinned history | 4,620 MiB | 2,310 MiB |

The index and recurrent state stay on device. The n-gram table can use freed VRAM, so check the
load log for its actual split. PCIe transfers can reduce throughput for long prefixes. Session
creation fails if the history does not fit in RAM beside `--ram-reserve-mib` or cannot be pinned.

## Two cards

`--gpu 0,1` on two alike cards with peer-to-peer access runs the model tensor parallel. Each card holds half the heads
of every Gated DeltaNet layer, one key/value head of every sparse-attention layer with the query heads that read it (and
that head's cache), half the rows of every expert and of the shared expert, and half the vocabulary of the head; the
indexer, the hyper-connections, the router and the embeddings run whole on both, so both cards select the same cells.
After every layer's mixer and after every FFN each card rounds its part of the block's output to FP16 and sends it to
the other, and the next hyper-connection read adds the two rounded parts, so both cards hold the same bits of the
residual streams; one card rounds the whole output the same way. In a decode window that read is also the kernel that
sends: its first blocks round and store the part, and the experts' sum is formed there too, so nothing else runs between
a block's last product and the exchange. Each card scores its half of the vocabulary; the second stores its logits
straight in the memory of the first, which draws. The weights take 10.2 GiB of each card and a 262,144-token context fits, drafter
included. Two named cards without peer access both ways, or with unlike
SM counts or shared memory, stop the start with the reason: the model never runs on one of them alone. At the start each
direction of the link is timed with copies (64 MiB for its speed, 8 KiB for its latency): the log's `link` line and the
engine's `p2p_gbps` and `p2p_us` facts in `/metrics`, first card to second, then back. `--diag-tp-check` compares after
every call what both cards hold whole (the last window's residual streams and head input, the indexer's state, the
n-gram history) bit for bit, and checks that each card's half of the Gated DeltaNet states is finite. `--profile` logs
each card's time in each stage of the decode windows ([diagnostics](../configuration/diagnostics.md)): a
hyper-connection read's time holds its wait for the other card's parts.

## Prompts

In both prompt and decode, sparse attention ranks blocks of four cells. Short prefixes use a single
radix selection per query. Longer prefixes count score ranges across tiles, using finer bins above 64.
They gather every block at or above the cutoff range in its original order. The exact selection uses the original FP32 scores
and the tail block's actual cell count. If the candidates exceed the buffer it reads the full row.
Ties favor the earlier block. Short and long windows have separate graphs so a replay respects its bound.

The [prompt path](../../src/models/qwen4exp/prompt.cpp) takes 2,048 rows at a time. On two GPUs it
groups four complete text chunks into 8,192 rows. Images and tails use the basic chunk size. An
ordinary text tail of up to eight rows runs as a decode window. The two slices share scratch in
stream order. Each keeps the original eight-query tiles and the reduction split of a 1,024-row
slice. Both devices finish reading the inputs before the exchange reuses that space. The
hyper-connection reads keep the decode arithmetic (the encode bit for bit, the low-rank products on the f16 tensor cores
from the exact E4M3 values); the dense int8-row matrices run on the int8 tensor cores against int8 activations a row,
the BF16 matrices (router, indexer, the Gated DeltaNet's gates, n-gram value and key) as FP16 rows made at load; the Gated DeltaNet
takes its 16-row chunks on the tensor cores; the routed experts run on the model's int8 tensor-core products
(`gsq_prompt`, `w4_experts_prompt`) over the chunk's (row, expert) pairs sorted by expert, each row rounded once (to q8_1
blocks for the IQ experts, to int8 under one scale for the int4 ones) and copied by its pairs, on a grid of only the tiles that hold pairs; the indexer's block scores run on the BF16 tensor cores
(queries and keys rounded to BF16, so a near-tie can select differently); the top-k and the indexer append are the
decode kernels over the chunk's queries; the attention takes eight adjacent rows a block over the union of their
selected 4-cell blocks, each block's keys and values staged once for the eight and each row multiplying its own cells, its
scores int8 products of the cache's codes, so a row's softmax runs over its neighbours' stages and its bits depend on
their selections. What each rounding costs is [measured](../precision/qwen4exp.md#the-engines-own-roundings). With two
cards each card embeds the n-grams and reads the hyper-connections of half the rows, from the embedding's layer on (the
reads before it take every row on both): a half's inputs cross to the other card before its mixer or FFN, and each
card sends the other the parts of the other's rows and adds the other's parts of its own. Inputs and parts are FP16, as
in a decode window: a read's output is rounded to FP16 before the block takes it. With two cards, chunks of 1,024 rows
or more run each half as two slices in row order, every slice read before any is mixed, so the copies run on a copy
stream under the other slice's work. A row's hyper-connection arithmetic is the same wherever it runs: those bits are
one card's reading every row in one call. The state a chunk leaves differs from the windows' only by those products'
rounding: teacher-forced perplexity after a 4,500-token prompt read either way agrees within 0.2% (17,988 rows), and the
rows' log probabilities differ as much as one card's from two cards'. The drafter's context takes only the request's
rows its window still reads once the last is read.

A served chat keeps checkpoints of what does not rewind (`--prompt-cache`, at the system prompt's and the last turn's
ends): on every card the Gated DeltaNet states and convolution histories, the n-gram history and each sparse-attention
layer's indexer tail, spare key and block position: 33 MB a card on two cards, 66 MB on one. The KV cells, the completed
blocks' pooled keys and the drafter's rings hold positions and stay valid below a checkpoint. The next turn of the chat
restores the checkpoint and reads only what follows it; its tokens and log probabilities are bit for bit those of a cold
read that stops at the same turn, on one card and on two, whatever the session decoded in between.

## Drafting

On when the pack has its `dflash2` section; `--spec 0` turns it off and `--spec N` caps the window (default 8: the last
accepted token and seven drafts). The drafter runs on the first card, beside the target, whatever the cards; a second card
only scores its part of the head. While a block runs, the rows that the last window keeps become the state:

- **Context.** Every forward row leaves the first hyper-connection read of layers 20, 24, 28, 32 and 36 (the five layers
  after the drafter's targets) in a tap; after the last one, on a stream of its own, `fc` over the five, a norm, and
  each draft layer's keys (normed per head, rotated) and values go to its ring of 2,112 cells. Rejected rows are written
  too: the next block or window at those positions overwrites them. A prompt's rows go in one batch a chunk.
- **Block.** The anchor's embedding and seven mask rows through five dense layers, each half (attention, MLP) between
  two dynamic two-tap convolutions; causal attention over the ring's last 2,048 positions and the block's own rows.
- **Drafts.** Each card scores the tokens of its half of the head; the second also holds the int8 head's first 14,336
  rows, so that both end together. For proposals the int8 head scores the first 32,768 and last 512 tokens plus one per
  group of 32 elsewhere, chosen by the largest target logit in the preceding window. With no preceding logits the first
  id wins each group. The int4 head scores every id. The card picks each row's 16 likeliest candidates and scores every
  pair of neighbouring rows' candidates, and the host walks one path from the anchor by logit plus that low-rank pair
  score. Each draft carries its chance, which the draft policy reads to pick the window
  (`include/granite/spec/draft_policy.hpp`).

The block's products are the pack's Q8_0 (or BF16 rounded to Q8_0) rounded once more to NVFP4 planes at load, the
context's projections stay Q8_0 (a prompt's rows read them as FP16), and the convolutions, norms, attention and selector run in fp32. The target checks
every draft with the full vocabulary. Greedy output matches plain decoding bit for bit. `--draft-log FILE` writes one line
a window.

## Chat, thinking and tools

The prompt is Qwen4's own encoder, not a Jinja template: compact thinking (`<think>...</think>` with no blank lines),
the effort in the system turn, tool results in a `tool` turn. Thinking is on by default; `enable_thinking: false`,
`chat_template_kwargs.thinking: false` or an effort of `none` turns it off.

| Client effort | The encoder's level |
| --- | --- |
| `none` | thinking off |
| `minimal`, `low` | `low` |
| `medium`, `high` | `high` |
| `xhigh`, `max` | `xhigh` |

Tool calls are `<tool_call><function=NAME><parameter=KEY>...` blocks, Qwen3.5's form; only the control token opens one,
so markup quoted in a message stays text.

## Images

The pack's projector (`vision/mmproj`, a `qwen3vl_merger` GGUF) runs in one of two places, with the same rows bit for
bit. `--vision dynamic` runs it in the engine (`--vision`): its weights wait in page-locked RAM, and each request's
pictures take a 1.5 GiB region of the main card, kept free at start from the n-gram table's VRAM share, and give it back.
`--vision cpu` or a GPU number runs it in the `granite-vision` sidecar (`--vision-external`). `--mmproj FILE` gives the
engine another file of the same projector type; another type stops the start. Send an OpenAI `image_url` content part
with a base64 PNG or JPEG data URL. The prompt workspace must fit on both cards.
The target replaces image pad embeddings with projected rows and applies interleaved
rotary positions to the attention and sparse indexer. The n-gram history keeps pad IDs.

## Limits

- The MTP drafter, prompt skip and parking a conversation out of VRAM (`--conversation-cache-mib`) are not
  built. A sampled window keeps a draft only when its own draw is the draft's token.
- On two cards a chunk under 1,024 rows waits for the other card's inputs and parts; a longer one copies them beside the
  work.

## Speed

`granite-bench` on two RTX 3090s at 270 W each, `--kv int8`, seed 42, each figure the mean of two processes in ABBA order:

| | GSQ-RCO IQ3_S | AutoRound W4G32 |
| --- | ---: | ---: |
| 16k prompt, `--spec 8` (tok/s) | 13,121 | 14,994 |
| 64k prompt, `--spec 8` (tok/s) | 12,812 | 14,582 |
| Decode, `--spec 0`: conversation, structured, prose (tok/s) | 268, 429, 257 | 285, 466, 272 |
| Decode, `--spec 8`: conversation, structured, prose (tok/s) | 436, 890, 359 | 464, 966, 401 |
| Window at `--spec 8`: conversation, structured, prose (ms) | 6.36, 8.08, 5.91 | 5.78, 7.36, 5.51 |
| Tokens a window at `--spec 8` | 2.77, 7.19, 2.12 | 2.68, 7.11, 2.21 |

A window is 7% to 9% shorter with W4G32 and a prompt reads 14% faster. The packs write different texts, so three fixtures
do not compare their acceptance. Over 569 paired prompts sampled at temperature 1, thinking off and on and up to 96k tokens
of context, W4G32 kept as many drafts: 2.76 tokens a window against 2.75, a mean paired change of +0.7% (95% interval −0.4%
to +1.9%), with the stock drafter in both and before the changes below.

Prompts of the same kind, 574 for each pack and up to 96k tokens, before and after the hyper-connections took larger tiles
and FP16 shares and the window's plan became records:

| | GSQ-RCO IQ3_S Uncensored | AutoRound W4G32 |
| --- | ---: | ---: |
| Window (ms) | 7.12 → 6.59 | 6.76 → 6.08 |
| Decode (tok/s) | 414 → 441 | 431 → 477 |
| Prompt (tok/s) | 10,720 → 11,978 | 12,260 → 13,905 |
| Tokens a window, mean paired change (95% interval) | +0.0% (−1.4% to +1.4%) | +1.6% (−0.04% to +3.3%) |

W4G32 before and after the prompt's FP16 and int8 products, the drafter's own block kernels and the launches beside a
window's: a window at `--spec 8` takes 5.73 → 5.47 ms in conversation and 7.28 → 6.88 ms in structured text, and a prompt
of 33,323 tokens reads at 15,270 → 18,826 tok/s at `--spec 0`. The tables above are older than these changes.

A cold prompt of 500,000 tokens read at 12,000 tok/s with W4G32 and 10,700 tok/s with IQ3_S before them, with
`--max-context 524288`.
