# Hy4.1-flash

Granite's `hy_v4_flash` path runs Tencent's Hy4.1-flash, a mixture-of-experts model with sliding-window and sparse attention, four
residual streams and a table of n-grams, in tensor parallel over two sm_86 cards. Build it with `-DGRANITE_MODELS=hy_v4_flash`,
`maintained` or `all` ([building](../building.md#models-in-the-build)). The supported pack keeps ISTA-DASLab's GSQ-RCO IQ2_XXS
build. What granite supports: [models](index.md). Rounding and validation: [precision](../precision/hy_v4_flash.md).

## Pack

One `.granite` file from the release's directory (its configuration, tokenizer and chat template; no weights are read from it) and
the files of [ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF):

```sh
python3 tools/convert/convert.py --checkpoint RELEASE_DIR --gguf Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf \
  --drafter dfly-Hy4.1-flash-BF16.gguf --mmproj mmproj-Hy4.1-flash-BF16.gguf \
  --sums SHA256SUMS --name "Hy4.1 flash GSQ-RCO" --out model.granite
python3 tools/model_file.py verify model.granite
```

| Tensors | Format |
| --- | --- |
| Routed experts | Q1_0, IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS, a type a layer and role, the GGUF's blocks bit for bit |
| Attention gate and output | IQ4_XS or Q4_K, a type a layer |
| Head; query up-projection and shared expert | IQ3_S; Q8_0 |
| The other projections, router, first layer's MLP, indexer, token embedding | BF16 |
| Norms, stream mixers, sinks, routing bias | FP32 |
| Drafter | BF16 where it makes the latent rows and the correction's way down, the rest Q8_0 as llama.cpp rounds it |

Blocks change place and nothing else: tiles of 16 rows by 256 columns, a part a card where the cards share a matrix by columns.
Once a card has read its tiles it reorders the code words of Q1_0, IQ2_XXS, IQ2_XS, IQ2_S and IQ4_XS inside each of them, so that a
kernel unpacks two steps of columns at a time, and leaves a gap after BF16 rows that would all start on the same memory channels. The
file stays as it is.
The router is FP32 in the GGUF and every value of it is a BF16 one; a value that is not stops the conversion. `--sums` names a list by
`sha256sum`: a source file that does not match its line stops it too. Without `--drafter` the pack is the same without a drafter.

### The n-gram table

The table (`Hy4.1-flash-Engram-BF16.gguf`, 118 GiB) stays a file of its own, larger than the machine's memory. `--engram FILE` is
required and the engine reads from the drive, past the system's cache, the 64 rows of 192 bytes that each token names. Keep it on
the fastest NVMe drive: a prompt asks for about 50 distinct rows a token, at random places.

## Architecture

Width 3,072, vocabulary 120,832, 42 layers over four residual streams that a hyper-connection mixes into and out of every block.

- **Attention.** Heads share one latent of 512 values and a turned key of 64 a position; a query's 192 plain values are taken into
  the latent's space. A learned sink takes a share of each head's probability, and a sigmoid gate multiplies its output. 30 layers have
  64 heads over the last 512 positions. 12 have 32 heads over 2,048 positions, in pools of four, that an indexer of 16 heads
  picks from the whole context.
- **Experts.** The first layer is dense. The others have 512 routed experts, 16 a token, in a latent of 1,536 values, and one
  shared expert.
- **N-grams.** Four layers add to the streams what the token's last bigram and trigram have in the table.

## Running the pack

```sh
bin/granite serve --model model.granite --engram Hy4.1-flash-Engram-BF16.gguf --gpu 0,1 --max-context 65536
```

The path takes exactly two alike cards with peer access and one session. Sparse layers keep int8 latents and BF16 turned keys, on
both cards by default. `--kv basinkv` is an explicit opt-in that keeps a resident prefix of each sparse cache on the cards and backs
the suffix with one shared mapped, pinned host allocation. It reduces device-cache residency at the cost of PCIe reads for cold
sparse rows. It does not page expert weights or reduce the resident expert set. Sliding-window rings remain on the cards in both modes.

A window's kernels replay from captured graphs, one a card for each shape of window: a shape's first window runs from the
stream, its second is captured. Processors that a launch leaves free take other work of the layer: the attention's output gate runs
beside the heads, the shared expert's first products beside the choice of the routed ones.

## Two cards

Both cards hold the same bits of the four streams, of the caches and of the routing. Each computes its share of every product: half
of the heads, of every expert's hidden rows, of the vocabulary in the embedding and the head. They exchange their parts of a
block's output, rounded to FP16, and add them in one order.

- **A window** (up to 16 rows) exchanges inside its kernels, through words in the other card's memory. Its first kernels start
  while the drive still reads its n-gram rows, and those that need the rows wait for the host's word that they are there.
- **A prompt** runs up to 2,048 rows at a time. From 769 rows on two waves share the cards: a card computes one while the other's
  parts cross the link. A block of most of its kernels fills a processor; the queries and the attention's output cut the blocks
  of the last round into pieces of fewer rows, so that fewer processors stand idle. A thread reads the n-gram rows a wave ahead.
  Prompts of fewer than 32 rows run as windows.

## Conversations

Going back up to 512 positions is a change of position: the sliding layers' rings still hold what a row reads. Further back a
conversation starts at a checkpoint, which holds the rings and the start of the pool that the next row is in. With
`conversation-cache-mib` set, a conversation that another one replaces is parked in RAM or on disk with its sparse caches.

## Drafting

The pack carries the release's DFly2.1 drafter: five dense layers that read the sparse layers' own caches, at the positions
the model picked for its last row, and a correction that lets each draft depend on the one before.

- `--spec` defaults to 8, the drafter's block: the last pick and seven drafts. `--spec N` lowers the cap, `--spec 0` turns drafting
  off and frees its memory. There is no `--drafter`.
- The model verifies the drafts in its next window, so a greedy reply is the reply `--spec 0` gives. A sampled request
  without a seed has its drafts drawn at the request's temperature, and a window keeps each by speculative sampling.

## Chat, thinking and tools

The server renders the pack's chat template and reads the reply by its control tokens: reasoning up to `</think>`, the answer, and
calls as `<tool_calls>` blocks. The release's tags end in a word of its own, `<tool_calls:opensource>`: the server reads it from
the template and the engine's grammar from the pack's vocabulary. Thinking is on by default. The template knows two levels of
effort: `none`, or `enable_thinking: false`, turns thinking off, and every other level is `high`. The pack's sampling defaults are
temperature 0.9 and top-p 1.

## Pictures

Enable them with `--vision dynamic` (config: `"vision": "dynamic"`) and send an OpenAI `image_url` content part. The encoder is
the pack's own (`vision/mmproj`), and it runs on the CPU in FP32: it takes no VRAM and leaves the context in place, but a large
picture waits for it. On 16 cores a picture of 640 by 320 pixels takes 1.0 s, one of 800 by 640 2.6 s and one of 2048 by 1536 37
s: scale pictures down to about 1000 pixels a side unless small print matters. A transparent picture lies on white. A picture is
scaled to a grid of 32-pixel cells, 4 to 4,096 of them, and one more than 200 times longer than wide is refused.

Its rows replace the pad tokens that the server writes between `<image_start>` and `<image_end>`, one a cell and one more at the end
of each line. They have positions on three axes, and the text goes on after the largest of them; they have no n-grams of their own.
The model reads a picture through the prompt's kernels, in waves of its own. A conversation has at most 1,024 pictures. Videos are
not read, and there is no sidecar: `--vision cpu` stops the start.

## Memory and speed

The most memory each card held during a request, and the least it had free:

| `--max-context` | Drafter | Prompt (tokens) | Used on GPU 0, GPU 1 (MiB) | Free (MiB) |
| ---: | --- | ---: | ---: | ---: |
| 65,536 | yes | 64,000 | 23,376, 23,394 | 770, 752 |
| 131,072 | yes | 124,945 | 23,898, 23,916 | 248, 230 |
| 196,608 | `--spec 0` | 191,161 | 23,960, 23,978 | 186, 168 |

The default caches are whole from the start: a longer prompt takes no more of them. With `--kv basinkv`, only the resident prefix
is on each card, half the context and at most 32,768 positions, and the remaining sparse rows use pinned host RAM: 258 MiB at
65,536 of context, 776 at 131,072 and 1,293 at 196,608. The weights take 21,904 MiB a card with the drafter and 21,421 without, a
position 8.1 KiB a card, in the 12 sparse layers alone before BasinKV paging; `hy_v4_flash_prompts_parity` checks that the
mapped suffix matches a resident cache bit for bit. Use 65,536 with the drafter: it leaves room for
whatever else is on the cards. Do not use 131,072 with the drafter on a card that also draws the desktop: another program's window
can take what is left. A longer context gains from `--spec 0`, which frees the drafter's memory. A start that does not fit says
so. The kernels take at most 196,608 of context.

The replies to the two longest prompts had both notes that stood a tenth and two thirds into the text. Pictures take 20 MiB a card
more.

`granite-bench` on two RTX 3090s at 270 W each, seed 7, built from `0fa7b599` (the commits that follow it on its branch change a test and
this page: the engine they build is the same file, byte for byte):

| With the drafter | |
| --- | ---: |
| 256-token prompt (tok/s) | 2,646 |
| 512-token prompt (tok/s) | 3,455 |
| 2k prompt (tok/s) | 4,384 |
| 16k prompt (tok/s) | 4,551 |
| 64k prompt (tok/s) | 4,444 |
| Decode: conversation, structured, prose (tok/s) | 217, 491, 170 |
| A window: conversation, structured, prose (ms) | 11.1, 16.0, 10.4 |
| Tokens a window: conversation, structured, prose | 2.41, 7.86, 1.77 |

Without it a token takes 7.64 ms, 131 tok/s.

## Limits

- The image encoder runs on the CPU alone.
- One session; no idle sleep and no lent VRAM.
- No other build of the model: the kernels are compiled for these sizes and these formats.
