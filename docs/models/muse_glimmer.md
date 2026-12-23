# Muse Glimmer 1.5 30B

Meta's Muse Glimmer 1.5 30B INT4 (architecture id `muse_glimmer`), built with `-DGRANITE_MODELS=muse_glimmer` or `all`
([building](../building.md#models-in-the-build)). It runs on two alike cards in tensor parallel, always, with the pack's
DFlash 2 drafter on the first card. It reads pictures with the release's vision tower. What granite supports:
[models](index.md). Rounding and validation: [precision](../precision/muse_glimmer.md).

## Pack

One file, `Muse-Glimmer-1.5-30B-INT4.granite` (15.0 GiB), built from the release's directory and its assistant's:

```sh
python3 tools/convert/convert.py --checkpoint Muse-Glimmer-1.5-30B-INT4 \
    --drafter Muse-Glimmer-1.5-30B-INT4-assistant --out Muse-Glimmer-1.5-30B-INT4.granite
python3 tools/model_file.py verify Muse-Glimmer-1.5-30B-INT4.granite
```

The converter requantizes nothing. The release stores each projection as 4-bit codes in groups of 256 columns with an
FP16 scale and offset per group, and the pack holds the same codes, scales and offsets, laid out as the tensor cores
read them:

| Tensors | Form |
| --- | --- |
| each layer's projections | two shares, one a card: 16 of the 32 query heads with one of the two key and value heads, half of the MLP's hidden rows |
| output head | two shares, half of the vocabulary each |
| token embedding | 4-bit codes row by row with their group scales and offsets, on both cards |
| norms | F32 |
| `dflash2.*` | the drafter ([drafting](#drafting)), with the converter's `--drafter` |
| `tokenizer/*` | the release's tokenizer and chat template |

The converter's `--drafter DIR` is the assistant checkpoint's directory. Without it the pack is 13.4 GiB and the engine
drafts from the prompt only ([drafting](#drafting)). The engine takes no `--drafter`: the drafter comes from the pack.
The vision tower is not in the pack: `--mmproj` reads Meta's projector file ([images](#images)).

## GSQ-RCO IQ3_S

The engine also runs [ISTA-DASLab's GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
GGUF, whose 313 searched tensors use twelve GGUF types between IQ1_S and Q4_K, with Q8_0 keys and values, an IQ4_XS
output head and a BF16 embedding. Its pack is 14.2 GiB with the drafter:

```sh
python3 tools/convert/convert.py --checkpoint Muse-Glimmer-1.5-30B-INT4 \
    --gguf Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
    --drafter Muse-Glimmer-1.5-30B-INT4-assistant --out Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.granite
```

`--checkpoint` gives the settings, the tokenizer and the chat template, which the GGUF has to match. Nothing is
requantized: each block of 256 weights keeps its codes, signs, grid indices and scales, in the order the int8 tensor
cores' lanes read them. Any of the thirteen types may stand at any projection, and the products pick theirs a tensor.
What differs from the INT4 pack:

- **Activations.** These weights were not trained with int8 inputs of one scale a token, so a row is rounded in two
  levels: 32 values share a scale, a 4-bit multiple of the step of their 256.
- **Products.** A thread decodes a block as it multiplies: grid indices through a table in shared memory, scales
  folded into the int8 weights where they fit exactly (Q2_K, Q3_K), int8 `mma.sync` with 32-bit sums. No weight is
  rounded. A window's launch takes all of a layer's products that read the same row; a prompt's takes tiles of 128
  tokens.
- **KV cache.** The global layers keep int8 values, a scale every 32, in cells of 288 bytes where the trained 4-bit
  ones take 160. `--kv basinkv` works the same way; `--kv basinkv-lossy` reads 4-bit cells alone and is refused.

What it costs in accuracy: [precision](../precision/muse_glimmer.md#gsq-rco-iq3_s). Speed and memory:
[measured](#iq3_s).

## Architecture

52 layers of width 6,656: attention with 32 query heads of 128 over 2 key and value heads, then a SwiGLU MLP of 19,968
hidden rows, each sublayer between a norm before it and one after it. 13 layers are global and read every position,
without positions of their own; 39 read a sliding window of 2,048 positions with rotary positions. Vocabulary 202,048.
The model was trained with its inference arithmetic: 4-bit weights, each product's input rounded to int8 by its
token's largest magnitude, and the global layers' keys and values kept at 4 bits in groups of 32. The engine runs that
arithmetic: integer products on the 4-bit tensor cores, exact per group.

## Two cards

Each card runs every layer on the same rows. It holds the residual and the norms whole and its share of each
projection: its query heads over its own key and value head, its half of the MLP's hidden rows, its half of the
vocabulary. A projection back to the residual is each card's part of the rows, so the cards add their parts twice a
layer, each part rounded to FP16 as it crosses the link. The input of such a projection is a row of which a card holds
half; the card rounds its half to int8 by that half's own largest magnitude, a step no coarser than the whole row's.
Both cards end every layer with the same bits of the residual, which `--diag-tp-check` compares.

A window's logits stay on the card that made them. For a greedy request, or a sampled one with `top_k` up to 64, no
`logit_bias` and no penalty, each card lists the first entries of its half of the vocabulary, the second card sends
its lists and the first card draws from the two: the picks a whole row gives, bit for bit, for 205 KB over the link
where 16 rows of logits are 6.5 MB. The second card's logits cross only when a row is read whole: `logprobs`, a
grammar's masked redraw, a penalty, a wider list.

The drafter's block goes through the head the same way. The first card rounds the block's rows and sends them
(108 KB), each card runs its half of the head and ranks its chunks of each row's log probabilities, and the second
card sends back its chunks' entries (212 KB): the entries a whole row gives, bit for bit.

A prompt of 1,536 rows or more crosses the layers in two stages instead, a card each. The second card runs the first
26 layers on a piece of 512 rows, both cards' shares of each projection one after the other, and sends the piece's
residual to the first card, which runs the other 26 while the second card is on the next piece. Nothing crosses the
link inside a layer. The two shares' parts are rounded to FP16 and added as the link would have, so a staged prompt
leaves the bits tensor parallelism leaves over the same pieces. A stage writes both heads of its layers' keys and
values, and the cards trade the other card's head when the prompt ends. A shorter prompt is read in tensor parallel,
in chunks of 2,048 rows.

A chunk's products run sixteen tiles of rows a block, a warp each, over 64 tokens whose operands the block reads once,
in squares of blocks that share what they read in the card's cache. A block asks for the next group's weights and
operands while it runs the products of the group it is on.

The attention deals its positions in tiles of 64 to 64 splits, a block a split for each eight rows, and a second
kernel merges the splits' sums. A decode window launches only the splits its positions fall in: 33 or 34 for a
sliding layer's 2,048 positions. A block stages a tile's keys and values in shared memory as FP16 rows, which the
tensor cores' operands are read from with `ldmatrix`; a global layer's next tile of cells arrives while a tile is
computed.

Between the products a row is one block. A window's residual norm reads each thread's elements of the update, the
residual and the gains at once and keeps its sums in the order a longer call's have: a row holds the same bits in
both.

`--gpu A,B` names the cards. The first makes the draws and holds the drafter, so name the card that drives no
display first. One card is refused.

## Memory

A card's own shares take 7.2 GiB and the other card's shares of its stage's layers 3.0 GiB more, copied from that
card when the pack is read. The drafter takes 1.2 GiB of the first card and 0.5 GiB of the second: its head is the
model's, a half on each card, and the second card holds half of each layer's MLP.
`--max-context` defaults to 8,192 and goes up to the model's 1,048,576:

| `--max-context` | MiB a card beside the weights |
| ---: | ---: |
| 32,768 | 909 |
| 262,144 | 1,609 |
| 524,288 | 2,409 |
| 1,048,576 | 4,009 |

A global layer keeps a position's keys and values as 4-bit cells; a sliding layer keeps a ring of its last positions in
FP16, which a checkpoint carries. A card keeps its own head of every layer and the other card's head of its stage's
layers.

## KV in RAM

Two opt-in values of `--kv` move cells of the global layers to pinned RAM. The rings of the sliding layers stay on the
cards.

- `--kv basinkv`: a stage's copy of the other card's head, which only a prompt of 1,536 rows or more reads. The stage
  takes it from RAM in segments of 65,536 positions and carries each row's sums from one to the next, so every reply is
  the one the cards alone give, bit for bit. A decode window does nothing new.
- `--kv basinkv-lossy`: every cell of both heads. A card keeps the first 131,072 positions of its own and 4,096 tiles of
  64 a layer besides. Prompts are exact, and so are replies up to 393,216 positions. Past that a window reads the
  resident positions and 131,072 others: the tiles whose keys a bound (each tile's middle and half range) says weigh
  most for any of its rows and heads, the latest ones always among them. The start reports the flag as lossy.

At `--max-context 1048576` with the drafter, two RTX 3090 at 270 W:

| | on the cards | `basinkv` | `basinkv-lossy` |
| --- | ---: | ---: | ---: |
| VRAM, first and second card | 15,199 and 16,373 MiB | 14,291 and 15,305 MiB | 13,117 and 14,133 MiB |
| pinned RAM, both cards | none | 2,080 MiB | 4,160 MiB |
| prompt of 131k tokens | 3,185 tok/s | 3,140 tok/s | |
| prompt of 475k tokens | 1,597 tok/s | 1,584 tok/s | 1,483 tok/s |
| 700 tokens after 475k | 138 tok/s | 138 tok/s | 135 tok/s |

The model fits the cards at its longest context without either, so they only free VRAM for something else.

Past its exact range the lossy cache chooses for a window's rows together, drafts included, and the size of a window
follows measured times: the same greedy request can give another text the next time, and a `seed` does not fix one.
What it costs in accuracy: [precision](../precision/muse_glimmer.md#lossy-kv-cache).

## Drafting

The pack's drafter is the release's assistant: five layers over a block of 16 rows, the model's last pick and 15 mask
rows, which read keys and values made from the model's residual after layers 1, 13, 25, 37 and 49. The block's rows go
through the model's own output head and a candidate selector that walks one token a row. The model verifies the drafts
in its next window, so a draft changes the speed and never what the text is drawn from.

- `--spec N` caps the window at N rows, `--spec 0` turns the drafter off. The default is the block, 16.
- The engine picks each window's size from the drafts' stated chances and the measured cost of a window.
- Where a prompt-lookup draft is likelier to pay, the window takes it instead.
- A sampled request with `top_k` up to 64 and no `seed` has the selector draw each draft from its own distribution at
  the request's temperature. The window keeps a draft with probability min(1, p / q), p the model's chance of it and
  q the selector's, and draws from what is left of p otherwise: every token has the model's distribution, and more
  drafts are kept than where the model's own draw must be the drafter's best guess.
- That holds only where no draw goes untested because of its own value or of a draw after it. A window of drawn
  drafts therefore grows a draft at a time, by the chances of the drafts before, and nothing else about the round is
  chosen by the draws: a lookup draft and the tree below are weighed against what the drafter's best guesses promise.
- A request with a `seed`, a greedy one or one with a wider list keeps the drafter's best guesses and the model's own
  draws: the same seed gives the same reply whatever the windows were.
- The selector also grows its candidates into a tree: the block's likeliest drafts, several of which may follow one
  token. Where the tree's first drafts promise more tokens per ms than the path, they are the window's rows: each row
  sits at its depth, reads its ancestors' keys and values and holds the bits of a window whose rows are its path. The
  window keeps the path the model's picks follow and moves its keys and values to that path's positions. A tree's
  rows draw as the model does, with or without a `seed`. `--draft-log` marks such a window with 2.
- A restored checkpoint starts the drafter's context again: its first windows after a restore draft from less.

The drafter's 4-bit projections were trained over floating point rows, so their inputs are rounded to 16 bits and
multiplied as four 4-bit planes. A layer's query, key and value projections are one product: their rows are loaded one
after the other, and the three small products each waited on its few warps' reads. A layer's MLP is two halves of its
hidden rows, a card each: the second card reads the MLP's input from the first, rounds its own hidden rows by their
own largest value and sends its part of the output, which the first card adds to its own. The pack holds the drafter
whole; the halves are cut when it is read. Its small BF16 projections run on the BF16 tensor cores, their weights put
in the
product's order when the model is attached: a thread's four pairs of a step are one 16-byte load.

## Chat, tools and thinking

The server uses the release's chat template. A reply is a list of messages, each addressed to a recipient:

| Recipient | Served as |
| --- | --- |
| `to=self` | reasoning |
| `to=user`, `to=commentary` | text |
| any other name | a tool call |

A call is an `<atem:function_calls>` block with one `<atem:invoke name="...">` and an `<atem:parameter>` per argument.
The tool grammar starts only where the block opens a message, right after its header: the same tag quoted inside the
reasoning is text.

The template names four reasoning efforts, `low`, `medium`, `high` and `xhigh`, and has no switch that turns the
reasoning off. `none` and `minimal` are served as `low`, `max` as `xhigh`. The release's sampling is temperature 1,
top-p 0.95 and top-k 64.

## Residual refusal edit

Granite can apply the residual edit published with
[`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)
without changing the INT4 pack. The edit is loaded at runtime and projected out of the attention and MLP updates before
the post-residual norm. Its two rank-1 bases per layer remain separate from the quantized weights and are copied to both
cards.

```sh
bin/granite --serve \
  --model /models/Muse-Glimmer-1.5-30B-INT4.granite \
  --edit /models/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/abliteration_edit.safetensors \
  --edit-strength 1.0 --gpu 1,0 --spec 0
```

The loader accepts the 52-layer, width-6656 F32 format and ignores auxiliary tensors in the safetensors file. Without
`--edit-strength` the file's own gains apply; a given strength replaces every gain and is limited to `[0, 2]`. Strength
zero leaves edit pointers disabled and is the baseline control. The source pack remains
reusable and rollback is a command-line or profile change. Record the edit SHA-256 alongside the pack provenance.

A short comparison of strengths: [precision](../precision/muse_glimmer.md#residual-edit).

## Measured

Two RTX 3090 at a power limit of 270 W each,
`granite-bench --gpu 1,0 -p 8192,32768,131072 -t conv,struct,prose --seed 7`:

| Test | tok/s | Tokens a window | Rows a window |
| --- | ---: | ---: | ---: |
| prompt of 7.4k tokens | 4,090 | | |
| prompt of 29k tokens | 3,991 | | |
| prompt of 116k tokens | 2,973 | | |
| conversation | 223 | 3.9 | 13.3 |
| structured output | 844 | 15.9 | 15.9 |
| prose | 151 | 2.5 | 8.7 |

With paths alone and no tree the three replies gave 164, 696 and 123 tok/s and with the tree 186, 704 and 128. The
rest is the round's cost, each step with the same tokens: the picks from each card's lists (188, 712, 130), each
card's half of the head over the drafter's block (193, 729, 132), the drafter's BF16 weights in the product's order
(195, 743, 136), the attention's launched splits (207, 782, 140), its partial sums stored as 16-byte words (208,
796, 141), a tree's nodes staged once for its rows (208, 797, 143), the residual norm's reads made at once (211,
814, 146), the drafter's query, key and value projections as one product and its MLP on both cards (223, 844,
151). When the tree landed, at temperature 1 and top-k 64 over three seeds, it gave the conversation 175 tok/s
against 158 and the prose 130 against 119.

The prompts read 3,479, 3,403 and 2,524 tok/s before a chunk's products asked for their next group ahead and ran
sixteen warps a block and the attention read its operands with `ldmatrix` (the table). Read in tensor
parallel alone, on the build before those two, they gave 2,924, 2,731 and 2,144 tok/s.

Without `--seed` the drafter draws its drafts ([drafting](#drafting)) and the text differs from run to run. Six runs
each at temperature 1 and top-k 64: the conversation 204 tok/s (189 to 221) and the prose 154 (146 to 158).

The pairs below were each measured on one earlier build. The tree against windows whose rows are always the drawn
path, six runs each: the conversation 177 tok/s against 160 and the prose 129 against 119; 48 replies of up to 1,200
tokens to each prompt in one `--serve` process: 163 against 156 and 123 against 118. Drawn paths against the
drafter's best guesses on a path, before the tree: the conversation 169 against 142 (three runs each), the prose 118
against 110 (twelve replies each); at temperature 0.6 and top-k 20, 167 against 154 and 115 against 115.

With `--spec 0` and prompt-lookup drafts alone the same tests gave 83, 144 and 78 tok/s. A window of one row takes
12.2 ms and one of 16 rows 16.0 ms; a block of drafts takes 2.9 ms.

Where a window's time goes, one row: the MLP's two products 7.0 ms, the attention's two 2.0 ms, the norms 0.9 ms, the
cards' two sums a layer 1.0 ms, the attention itself 0.75 ms and the head 0.4 ms. The products read 7.2 GiB of weights
a window on each card. At 16 rows the products and the norms take 5 to 10% more, the sums 2.8 ms and the attention
itself 1.5 ms. A sum is 7 us and 213 KB each way at 16 rows, which cross at 12 GB/s: the link's rate, whatever the
width of the stores.

A prompt in tensor parallel spends a third of its time on the link: each sum moves the chunk's rows both ways. A staged
prompt spends none there, and both cards then draw their power limit from the first piece to the last: a stage of a
512-row piece takes about 105 ms, four fifths of it in the products. Past 100k positions the global layers' attention over
every earlier position takes a growing part.

Quality against the checkpoint in exact arithmetic: [precision](../precision/muse_glimmer.md#validation).

### IQ3_S

Same command and session as the INT4 pack beside it, order A B B A, the mean of two runs:

| Test | IQ3_S | INT4 |
| --- | ---: | ---: |
| prompt of 7.4k tokens | 2,801 | 4,126 |
| prompt of 29k tokens | 2,829 | 4,067 |
| conversation | 226 | 221 |
| structured output | 793 | 835 |
| prose | 142 | 150 |

A block of these types takes more work to decode than 4-bit codes, and a prompt has no memory traffic to hide it
behind: both cards run at their power limit. At `--max-context 1048576` the caches and buffers take 6,572 and
6,286 MiB beside the 11,314 and 10,511 of weights, and 5.2 GiB of the fuller card stay free.

`--kv basinkv` moves 3,744 MiB of int8 cells to pinned RAM, which leaves 4,620 and 4,622 MiB beside the weights and
7.2 GiB free. A prompt of 100,000 tokens reads at 2,425 tok/s against 2,455, and the 300 rows scored after it and a
greedy reply of 300 tokens are the same bits.

A prompt of 950,346 tokens reads in 19 minutes, 842 tok/s, and the reply after it runs at 129 tok/s, both on the cards.

## Images

Enable the tower with `--vision dynamic --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (config: `"vision": "dynamic"`
and `"mmproj"`), the projector from
[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF): llama.cpp's clip
GGUF (projector `muse-glimmer-1.5`) with the release's 4-bit weights as Q4_1 and its int8 weights as Q8_0, the same
bits, read in place. A pack with a `vision/mmproj` section of that projector needs no `--mmproj`; without either,
`--vision` stops the start, and so do the sidecar modes. A picture is resized with Lanczos, as the release's processor
resizes it, to a grid of 28-pixel cells under 4,096 tokens, and its rows replace the `<|patch|>` tokens the server
writes for it between `<|image_start|>` and `<|image_end|>`. The tower's 50 layers run on the first card: weights wait
in page-locked RAM (1.55 GiB) and stream a layer at a time through BF16 products with an FP32 residual, and an 845 MiB
region stays free on that card, which leaves the 1,048,576-position context in place. A 640×488 picture (374 rows)
takes 0.2 s, a 2875×1500 one (4,048 rows) 2.9 s. How its rows compare with the release's:
[precision](../precision/muse_glimmer.md#images). Videos are not read.

## Limits

- Two cards, one session: one card, or more than one session, is refused.
- No video.
- The key and value cache has one form a pack: the trained one for INT4, int8 for the GGUF.
