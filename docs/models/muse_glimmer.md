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
| `dflash2.*` | the drafter ([drafting](muse_glimmer-drafting.md)), with the converter's `--drafter` |
| `tokenizer/*` | the release's tokenizer and chat template |

The converter's `--drafter DIR` is the assistant checkpoint's directory. Without it the pack is 13.4 GiB and the
engine drafts from the prompt only ([drafting](muse_glimmer-drafting.md)). The engine takes no `--drafter`: the
drafter comes from the pack. The vision tower is not in the pack: `--mmproj` reads Meta's projector file
([images](#images)).

## GSQ-RCO IQ3_S

The engine also runs [ISTA-DASLab's GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
GGUF, whose 313 searched tensors use twelve GGUF types between IQ1_S and Q4_K, with Q8_0 keys and values, an IQ4_XS
output head and a BF16 embedding. Its pack is 14.2 GiB with the drafter:

```sh
python3 tools/convert/convert.py --checkpoint Muse-Glimmer-1.5-30B-INT4 \
    --gguf Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
    --imatrix imatrix_unsloth.gguf_file \
    --drafter Muse-Glimmer-1.5-30B-INT4-assistant --out Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.granite
```

`--checkpoint` gives the settings, the tokenizer and the chat template, which the GGUF has to match. Nothing is
requantized: each block of 256 weights keeps its codes, signs, grid indices and scales, in the order the int8 tensor
cores' lanes read them. Any of the thirteen types may stand at any projection, and the products pick theirs a tensor.
`--imatrix` is an importance matrix of the model,
[unsloth's](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) for one. It names the columns apart below, and a
pack made without it reads its prompts as it does its windows. What differs from the INT4 pack:

- **Activations.** These weights were not trained with int8 inputs of one scale a token, so a row is rounded in two
  levels: 32 values share a scale, a 4-bit multiple of the step of their 256.
- **Columns apart.** The largest values of an input stand in the same few columns whatever the token. In a chunk of a
  prompt, the attention's two inputs and the MLP's first keep 64 of them, which the pack names, in FP16. The others are
  int8 with a step every 128 columns, which needs no multiples. The start takes the weights of those columns out of the
  blocks as FP16, 295 MiB on each card.
- **Products.** A thread decodes a block as it multiplies: grid indices through a table in shared memory, scales
  folded into the int8 weights where they fit exactly (Q2_K, Q3_K), int8 `mma.sync` with 32-bit sums. No weight is
  rounded but those of the columns apart. The MLP's first projection holds the IQ3_S and IQ3_XXS indices with their
  values' signs beside them, and its table the signed values. A window's launch takes all of a layer's products that
  read the same row; a prompt's takes tiles of 128 tokens.
- **KV cache.** The global layers keep int8 values, a scale every 32, in cells of 288 bytes where the trained 4-bit
  ones take 160. `--kv basinkv` works the same way.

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
layer, each part rounded to FP16 as it crosses the link. A window's part crosses from the projection's own kernel, a
block's rows as soon as the block has them; a prompt's chunk crosses after it. The input of such a projection is a row
of which a card holds half; the card rounds its half to int8 by that half's own largest magnitude, a step no coarser
than the whole row's.
Both cards end every layer with the same bits of the residual, which `--diag-tp-check` compares.

A window's logits stay on the card that made them. For a greedy request, or a sampled one with `top_k` up to 64, no
`logit_bias` and no penalty, each card lists the first entries of its half of the vocabulary, the second card sends
its lists and the first card draws from the two: the picks a whole row gives, bit for bit, for 205 KB over the link
where 16 rows of logits are 6.5 MB. The second card's logits cross only when a row is read whole: `logprobs`, a
grammar's masked redraw, a penalty, a wider list.

The drafter's block goes through the head the same way. The first card rounds the block's rows and sends them
(108 KB), each card runs its half of the head and ranks its chunks of each row's log probabilities, and the second
card sends back its chunks' entries (212 KB): the entries a whole row gives, bit for bit.

A prompt of 48 rows or more is cut in pieces of up to 1,024 rows that the cards take in turn. A card runs its piece
through every layer alone, with both shares of the weights, and sends each layer's keys and values to the other card
once they are made: 1 KB a row, which that card's piece, the next one, reads in the same layer a little later. Up to 32
rows beyond whole tiles of 128 on both cards are read in tensor parallel after them, as a shorter prompt is. Both shares
of a projection run side by side, on two streams, their products write their parts in FP16, and the card adds them as
the link would have. Rows read with no logits stop at the last layer's keys and values, which is all a later row reads
of it.

Where whole layers on both cards would leave less than 1.75 GiB free on one, a start says so in its log and a prompt of
256 rows or more crosses the layers in two stages instead, for the same bits. IQ3_S always has stages, from 1,024 rows
on. The second card runs the first 26 layers on a piece and sends its residual to the first card, which runs the other
26 while the second card is on the next piece. A piece is 128 rows, 256 from a prompt of 640 on and 384 from 1,536 on
and for IQ3_S. The first card also runs the MLP of layer 25 for three rows in eight, so that both stages take the same
time, and the cards trade the rows of the other card's head before and after the prompt.

A long chunk's products run 256 rows by 128 tokens a block: what the block reads of a group stands in its shared memory,
and each value read from there feeds as many tensor core products as the registers can hold sums for. A long prompt runs
under the power limit, where a byte read less is worth more than a cycle. The MLP's first product ends with the SwiGLU,
so its rows go to the card's memory once, half as many. A chunk of another shape takes blocks of 256 rows by 64 tokens.

The attention deals its positions in tiles of 64 to 64 splits, a block a split for each eight rows, and a second
kernel merges the splits' sums. A decode window needs only the splits its positions fall in, 33 or 34 for a sliding
layer's 2,048 positions: the other blocks end at once. A prompt's piece takes fewer splits, and over a global layer's
8,192 positions or more as many as leave the fewest processors idle. A block stages a tile's keys and values in shared
memory as FP16 rows, which the tensor cores' operands are read from with `ldmatrix`; a global layer's next tile of
cells arrives while a tile is computed.

Between the products a chunk's row is one block, which holds its values in registers from the first read to the
rounding. A window has too few rows to fill a card that way, so each of its rows is dealt to four to eight blocks,
which meet in the card's memory for the row's norm and its largest value. A window's residual norm tells the other card
that this card's part has crossed, reads its own arrays while it waits for the other's, and adds that part itself. The
next product is the same launch: its blocks ask for their first weights while a few of them run the norm.

A window's layers are graphs, captured on each card the first time the window's number of rows is seen, once for a path
and once for a tree, and cut at the layers the drafter reads. The kernels read the window's position from the card's
memory, so a graph serves every window of its size. With `--profile` the same kernels are launched one by one.

`--gpu A,B` names the cards. The first makes the draws and holds the drafter, so name the card that drives no
display first. One card is refused.

## Memory

A card's own shares take 7.2 GiB and the other card's shares, copied from that card when the pack is read, 5.9 GiB more,
or 3.0 GiB where a prompt has stages. The drafter takes 1.2 GiB of the first card and 0.5 GiB of the second: its head is
the model's, a half on each card, and the second card holds a part of each layer's MLP. The windows' graphs grow to about
120 MiB a card as windows of new sizes come.

`--max-context` defaults to 8,192 and goes up to the model's 1,048,576:

| `--max-context` | MiB a card beside the weights |
| ---: | ---: |
| 32,768 | 929 |
| 262,144 | 1,839 |
| 524,288 | 2,879 |
| 1,048,576 | 4,959 |

A global layer keeps a position's keys and values as 4-bit cells; a sliding layer keeps a ring of its last positions in
FP16, which a checkpoint carries. A card keeps its own head of every layer and the other card's head of the layers it
runs whole.

## KV in RAM

`--kv basinkv` gives a long prompt stages and moves cells of the global layers to pinned RAM: a stage's copy of the
other card's head, which only a prompt of 256 rows or more reads. The stage takes it from RAM in segments of 65,536
positions and carries each row's sums from one to the next, so every reply is the one the cards alone give, bit for bit.
A decode window does nothing new, and the rings of the sliding layers stay on the cards.

At `--max-context 1048576` with the drafter:

| | on the cards | `basinkv` |
| --- | ---: | ---: |
| VRAM, first and second card | 20,447 and 19,469 MiB | 15,311 and 14,291 MiB |
| pinned RAM, both cards | none | 2,080 MiB |

With it a prompt of 131k tokens is read at 3,582 tok/s and one of 475k at 1,985 tok/s, after which 520 tokens come at
100 tok/s. The model fits the cards at its longest context without it, so it only frees VRAM for something else.

## Drafting

The pack's DFlash 2 drafter proposes up to 15 tokens a window, as a path or a tree, and the model verifies them in its
next window: a draft changes the speed and never what the text is drawn from. `--spec N` caps the window at N rows
(default 16) and `--spec 0` turns the drafter off. How it works: [drafting](muse_glimmer-drafting.md).

## Chat, tools and thinking

The release's template addresses each message of a reply to a recipient. `to=self` carries reasoning, and `to=user`
and `to=commentary` carry text. Any other recipient can carry a tool call, as can a recipient named as a tool in the
request. With `tool_choice` omitted or set to `auto`, the server recognizes calls even without tool definitions.
With explicit `tool_choice: "none"` or `{"type": "none"}`, it returns the call block as text, including in a stream.

A call is an `<atem:function_calls>` block with one `<atem:invoke name="...">` and an `<atem:parameter>` per argument.
The tool grammar starts only where the block opens a message, right after its header. The same tag quoted inside the
reasoning is text. So are `<|start|>`, `<|message|>` and `<|eom|>` where the model spells them in ordinary tokens.

The template names four reasoning efforts, `low`, `medium`, `high` and `xhigh`, and has no switch that turns the
reasoning off. `none` and `minimal` are served as `low`, `max` as `xhigh`. The release's sampling is temperature 1,
top-p 0.95 and top-k 64.

A thinking budget caps the engine's pass, so the reply goes on from the rows the session holds. After any other cut (a
stop string, a client that leaves) the next request can read the reply again as a prompt. Rows read that way differ from
decode rows in their last bits, so the text after such a cut can vary at temperature 0.

## Residual refusal edit

Granite can apply the residual edit published with
[`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)
over either pack, which stays as it is. The edit is loaded at runtime and projected out of the attention and MLP
updates before the post-residual norm. Its two rank-1 bases per layer remain separate from the quantized weights and
are copied to both cards.

```sh
bin/granite --serve \
  --model /models/Muse-Glimmer-1.5-30B-INT4.granite \
  --edit /models/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/abliteration_edit.safetensors \
  --edit-strength 1.0 --gpu 1,0 --spec 0
```

The loader checks the 52-layer, width-6656 F32 edit before applying any override. Each attention and MLP writer
needs a unit vector (squared norm within `1e-4` of one) and a gain in `[0, 2]`. Auxiliary F32 tensors count toward the
safetensors layout but do not affect the projection. Keys must be unique and metadata values must be strings. `--edit-strength` requires `--edit` and replaces every gain
with a value in `[0, 2]`. A zero gain leaves that writer unedited. If all gains are zero, the model runs the
unedited baseline without uploading any edit vectors. The source pack remains
reusable and rollback is a command-line or profile change. Record the edit SHA-256 alongside the pack provenance.

A short comparison of strengths: [precision](../precision/muse_glimmer.md#residual-edit).

## Measured

Two RTX 3090 at a power limit of 270 W each,
`granite-bench --gpu 1,0 -p 48,512,1024,2048,8192,32768,131072 -t conv,struct,prose --seed 7`:

| Test | tok/s | Tokens a window | Rows a window |
| --- | ---: | ---: | ---: |
| prompt of 0.2k tokens | 4,229 | | |
| prompt of 0.6k tokens | 4,794 | | |
| prompt of 1.1k tokens | 4,952 | | |
| prompt of 2.0k tokens | 5,598 | | |
| prompt of 7.4k tokens | 5,537 | | |
| prompt of 29k tokens | 5,241 | | |
| prompt of 116k tokens | 4,037 | | |
| conversation | 263 | 3.8 | 11.1 |
| structured output | 1,023 | 15.9 | 15.9 |
| prose | 184 | 2.6 | 9.6 |

A window of one row takes 10.5 ms and one of 16 rows 12.5 to 13.1 ms; a whole round, with its block of drafts, 14.1 to
15.5 ms. Reading the weights alone takes 7 ms of any window: 7.2 GiB on each card.

A prompt in tensor parallel spends 35 to 40% of its time on the link: each sum moves the chunk's rows both ways. Pieces
taken in turn spend none waiting there, and both cards draw their power limit from the first piece to the last. Past
100k positions the global layers' attention over every earlier position takes a growing part.

Quality against the checkpoint in exact arithmetic: [precision](../precision/muse_glimmer.md#validation).

### IQ3_S

The same tests beside the INT4 pack, the mean of two runs or more:

| Test | IQ3_S | INT4 |
| --- | ---: | ---: |
| prompt of 2.0k tokens | 2,801 | 5,598 |
| prompt of 7.4k tokens | 3,158 | 5,537 |
| prompt of 29k tokens | 3,158 | 5,241 |
| conversation | 233 | 263 |
| structured output | 860 | 1,023 |
| prose | 161 | 184 |

A block of these types takes more work to decode than 4-bit codes, and a prompt has no memory traffic to hide it
behind: both cards run at their power limit. At `--max-context 1048576` the caches and buffers take 6,523 and
6,237 MiB beside the 11,715 and 10,857 of weights, and 4.5 GiB of the fuller card stay free before the windows' graphs.

`--kv basinkv` moves 3,744 MiB of int8 cells to pinned RAM, which leaves about 4.5 GiB beside the weights and
6.5 GiB free. A prompt of 100,000 tokens reads at 2,758 tok/s against 2,790, and a greedy reply of 586 tokens after it is
the same bits.

An earlier build read a prompt of 950,346 tokens in 19 minutes, 842 tok/s, with the reply after it at 129 tok/s, both
on the cards.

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
