# NemoChonk Nano 95B A7B

Granite's `mistral5` path runs the NemoChonk Nano 95B A7B hybrid Mistral 5 pack in tensor parallel over two sm_86 cards,
built with `-DGRANITE_MODELS=mistral5` or `all` ([building](../building.md#models-in-the-build)). The supported local pack
keeps routed experts in IQ3_XXS and the trunk in MXFP6. What granite supports: [models](index.md). Rounding and
validation: [precision](../precision/mistral5.md).

## Pack

One `.granite` file. Two migrations write the supported form from a migrated Nano pack (MXFP4 routed experts, MXFP8
blocks and head):

```sh
python3 tools/migrations/mistral5_iq3.py Nano.granite IQ3_XXS.gguf Nano-IQ3_XXS.granite
python3 tools/migrations/mistral5_mxfp6.py Nano-IQ3_XXS.granite model.granite
python3 tools/model_file.py verify model.granite
```

`mistral5_iq3.py` checks the GGUF against the SHA-256 it pins and every MoE layer's router rows against the pack, then
copies the 28 routed layers' IQ3_XXS experts unchanged. The MTP layer's experts stay MXFP4; nothing reads them.
`mistral5_mxfp6.py` rounds the blocks' MXFP8 matrices and the head once to MXFP6 ([migration](../../tools/migrations/README.md)).
A pack whose routed experts are still MXFP4 is refused.

## Architecture

Width 3,072, vocabulary 262,144. 40 mixers: 32 DeltaProduct layers (24 heads, three Householder steps, a four-tap
convolution) with a fixed recurrent state, and 8 sparse attention layers whose 16 query heads share one key and value
head and read the 2,048 positions a four-head indexer selects. 28 mixers are followed by 512 routed experts (top 10) and a
shared expert, 4 by a dense MLP. `--kv` stores the sparse layers' keys and values: `fp8` (the default), `int8`, or
`basinkv`, the `fp8` rows with most of them [in RAM](#kv-in-ram).

## Running the pack

Use one session, two peer cards and an explicit KV format.

```sh
bin/granite --serve \
  --model /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  --gpu 1,0 --expert-mode tp --kv fp8 --spec 0 --max-context 262144
```

The path requires two cards and one session; `--spec 0` is the default without a [drafter](#drafting).

## KV in RAM

`--kv basinkv` keeps the sparse layers' `fp8` rows of the first 65,536 positions (at most half the context) on each card
and the rest in one pinned copy that both cards read, for contexts the cards have no room for. The indexer's keys and the
recurrent states stay on the cards. A call fetches the rows its indexer selected and the card does not hold, one position
at a time, into 131,072 slots the eight layers share, and the attention reads them in the order it always does: the text
is that of `--kv fp8`, bit for bit. The start stops when the history does not fit in RAM beside `--ram-reserve-mib`.

Two RTX 3090 at 270 W, IQ3_XXS experts in tensor parallel, `--spec 8`. At 262,144 positions it leaves 700 MiB more free
on each card than `fp8`; greedy replies after 19k, 89k and 213k tokens were the same text.

| | `fp8` | `basinkv` |
| --- | ---: | ---: |
| prompt of 19k tokens | 3,172 tok/s | 3,158 tok/s |
| prompt of 89k tokens | 3,030 tok/s | 3,008 tok/s |
| prompt of 213k tokens | 2,766 tok/s | 2,656 tok/s |
| 400 tokens after 213k | 146.9 tok/s | 144.6 tok/s |
| prompt of 483k tokens | no room | 1,803 tok/s |
| prompt of 920k tokens | no room | 1,268 tok/s |

`--max-context 1048576` starts with 336 MiB free on the tighter card and 3,960 MiB pinned, without `--vision`. Sixteen codes
spread over 483k and over 920k tokens of documents all came back.

## Two cards

`--gpu A,B` names the pair, the first the main card. One card, a third card or a second session stops the start. Both
cards read the residual streams, route and run the indexer whole. Each holds half the DeltaProduct heads, half the
attention's query heads with the one key and value head, half the rows of every up projection and of the head, and half
the columns of every projection back to the streams.

`--expert-mode` places the routed experts:

- `peer` (the default): whole experts, up to half of each layer's on the first card and the rest on the second; what
  does not fit stays in mapped page-locked RAM.
- `tp`: every expert split across the pair (up by rows, down by blocks of columns). All of them must fit on the cards,
  or the start stops.

## Drafting

The pack carries no drafter. A DFlash 2 drafter is a file of its own, converted once and given with `--drafter`. The
converter reads the release's drafter and [tlwu's](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2), which
keeps more drafts everywhere but in short function calls ([the comparison](#two-drafters)):

```sh
python3 tools/convert/mistral5_dflash2.py NemoChonk-Nano-95B-A7B-DFlash2 drafter.granite
bin/granite --serve --model model.granite --drafter drafter.granite \
  --gpu 1,0 --expert-mode tp --kv fp8 --max-context 262144
```

`mistral5_dflash2.py` reads the checkpoint's `config.json` and `model.safetensors` and writes a `dflash2` section of
tensors and the geometry the engine checks against the pack. The projections are rounded to MXFP6 (`--codes e2m3`, the
default; 946 MB, 2.8% relative RMS error) or MXFP8 (`--codes e4m3`; 1.1 GB, 2.7%); the selector's tables, the
convolutions' kernel projections, the norms and the base kernels keep the checkpoint's values. The drafter reuses the
pack's token embedding and output head.

- `--drafter FILE` alone verifies windows of at most 8 rows; `--spec N` sets the cap, up to the drafter's block of 16.
  `--spec 0` turns the drafter off, and `--spec` above 1 without the file is refused.
- Both drafters are five layers over a block of 16 rows: the model's last pick and 15 mask rows. They read keys and
  values made from the model's residual after five mixers, kept per layer in a ring.
  - The release's reads mixers 0, 10, 19, 29 and 39, over the last 4,096 positions for four layers and the last 16,384
    for the fifth, whose heads are not rotated. A row reads the whole block.
  - tlwu's reads mixers 2, 11, 21, 31 and 39, over the last 2,048 positions. It is causal: a row reads no row after it.
    Its `config.json` counts every sublayer (`tap_mode: readout`), and the converter turns those slots into mixers.
- Each layer wraps its attention and its MLP in a convolution over the block's rows, whose kernel is the layer's base
  kernel plus one the rows project themselves. The engine's has four taps; the converter fills a two-tap one with zeros.
- The block's rows after the pick go through the model's head. A selector then walks one token a row through each
  row's 20 likeliest tokens. The release walks 32; here the width does not move the drafts kept (1,005 of 1,902 with
  20, 1,003 of 1,917 with 12 and 1,009 of 1,973 with 6, over 12 greedy turns).
- The model verifies the drafts in its next window, so a draft changes the speed and never the text: a greedy reply is
  the reply `--spec 0` gives.
- The engine sizes each window from the drafts' stated chances and the measured cost of a window. Windows are paths,
  not trees.
- A greedy request's drafts are the selector's best guesses. A sampled request that gives no seed has its drafts
  drawn from the selector's scores at the request's temperature, and a window keeps each by speculative sampling, so
  the tokens keep the model's distribution: at temperature 0.7 that is 205.6 against 199.6 tok/s for the best guesses
  (three runs each of 12 turns). A request with a seed keeps the best guesses, and its reply is `--spec 0`'s.
- A prompt leaves the drafter the context of its last 16,384 positions. A restored checkpoint starts that context
  again.

### Drafter on two cards

The drafter's layers run on the first card. A layer's MLP is two halves of its hidden rows, a card each: the second card reads
the MLP's input from the first and sends back its part of the output. The head is the model's, half of the vocabulary on
each card; the first card ranks and merges the rows' candidates. The selector's tables and its walk are the second
card's. That split leaves both cards room for 262,144 positions with an fp8 cache: 22.9 and 23.2 GiB at the peak against
22.4 and 22.5 GiB without the drafter.

A window of drafts may be dropped from its first wrong draft. The session holds the recurrent state before such a
window and keeps each DeltaProduct layer's prepared rows, so the rows it keeps are scanned again from the held state
instead of run through the model.

### Measured

Two RTX 3090 at 270 W, IQ3_XXS experts, MXFP6 trunk, the release's drafter in MXFP6, fp8 cache, `--spec 8` against
`--spec 0`, runs in ABBA order, greedy or seeded so both sides write the same tokens.

| | `--spec 0` | `--spec 8` | drafts kept |
| --- | ---: | ---: | ---: |
| `granite-bench` conversation | 159 tok/s | 305 tok/s | 70% |
| `granite-bench` structured output | 155 tok/s | 665 tok/s | 100% |
| `granite-bench` prose | 157 tok/s | 535 tok/s | 94% |
| eight chat prompts, 600 tokens each, 262,144 context | 158.4 tok/s | 210.2 tok/s | 59% |
| after 8k tokens of code | 153.6 tok/s | 170.4 tok/s | 54% |
| after 32k tokens of code | 148.4 tok/s | 142.7 tok/s | 39% |
| after 97k tokens of code | 144.8 tok/s | 147.8 tok/s | 47% |
| after 228k tokens of code | 136.0 tok/s | 144.2 tok/s | 41% |

On the chat prompts the first draft is kept 62.6% of the time and a window yields 2.2 tokens; the release states 68.2%
and 2.57 tokens on its greedy prompts for the unquantized model. The drafter's pass takes 2.2 ms while its rings are short and 3.0 ms once they are
full, beside a decode step of 6.3 to 7.4 ms: the attention over the rings 1.5 ms, the MLPs 1.0 ms and the head 0.6 ms.
Where few drafts are kept, as after the 32k prompt, the pass costs more than its drafts save.

`--spec 12` and `--spec 16` only gain on the structured fixture (853 and 1,036 tok/s) and lose 2% on the chat prompts.
An MXFP8 drafter is no faster (566 against 573 tok/s over the three fixtures).

### Two drafters

Same pack and cards, `basinkv` cache, 524,288 positions, `--spec 8`. Sampled at temperature 1 and min_p 0.005 without a
seed, but for the greedy row. The intervals are 95%, resampling whole prompts.

| Prompts | Release's | tlwu's | tokens a second |
| --- | ---: | ---: | ---: |
| 300 public prompts, five kinds | 1.91 tokens a window | 2.02 | +9.8% [+8.1, +11.4] |
| of them, 38 function calls | 2.64 | 2.36 | −5.1% [−10.7, +0.2] |
| 120 of them, greedy | 2.11 | 2.28 | +12.1% [+10.2, +14.0] |
| 72 agent turns after 3k to 16k tokens | 1.57 | 2.00 | +33.5% [+29.2, +38.4] |
| 28 agent turns after 32k or 96k tokens | 1.63 | 1.96 | +26.7% [+17.8, +36.7] |

tlwu's pass is also shorter, since its rings are: a window takes 3.5 to 5% less time and the cards hold 110 and 286 MiB
less at the peak. The two write the same greedy text (120 of 120 replies).

### Limits

- A thinking budget caps the pass itself, so the reply goes on from the rows the session holds. A reply cut any other
  way before the end of the last window (a stop string, a client that leaves, a budget on a request whose output cap
  the engine fits to the context) is read again from the prompt's checkpoint: a conversation resumes at a checkpoint
  or where the session stands, which is the window's end. The rows read that way differ from decode rows in their last
  bits, so the text after such a cut can differ from `--spec 0`.
- No draft trees: the DeltaProduct layers hold one recurrent state, which a window's rows follow in order.

## Chat, thinking and tools

The server uses the `mistral5` encoder (`serve/models/mistral5.py`, following the release's v15 instruct tokenizer; there
is no Jinja template). Reasoning uses `[THINK]` ... `[/THINK]` and calls use `[TOOL_CALLS]NAME[ARGS]{json}`.

The encoder accepts three `reasoning_effort` settings (`low`, `high` as the release default, and `max`). There is no
switch to turn reasoning off, so `enable_thinking: false` renders as `low`. Numeric effort values are refused.

| Client effort | Encoder setting |
| --- | --- |
| `none`, `minimal`, `low` | `low` |
| `medium`, `high` | `high` |
| `xhigh`, `max` | `max` |

### JSON formats

Under a `json_schema` format the server opens the system prompt with "Your output should be an instance of a JSON object
following this schema: " and the schema, as [Mistral's API does](https://docs.mistral.ai/inference/conversations/structured-output/custom),
ahead of the client's own system prompt. The grammar alone holds the reply to the schema but does not tell the model of it
while it thinks. A `json_object` format states nothing: describe the object in the prompt.

48 replies each, right answers when the prompt does not name the fields:

| Requests | Grammar alone | Schema stated |
| --- | ---: | ---: |
| Arithmetic, two plain fields | 43 | 48 |
| Fields with units, formats and enums | 35 | 46 |

The second set took 4,006 reply tokens instead of 10,490. The schema adds its own length to the prompt (75 tokens there), and
a conversation that turns the format on or off reads its prompt again from the start.

## Images

Enable in-engine vision with `--vision dynamic` (config: `"vision": "dynamic"`). `src/models/mistral5/vision.cpp`
implements the release's image preprocessing (`mistral_common` normalization and bicubic resizing) and runs the encoder
on the main card using cuBLAS (BF16 in, FP32 out), streaming the encoder's BF16 weights one layer at a time from
page-locked RAM. The pack's `mistral5.vision.block_count` says it carries the encoder. `--mmproj FILE` reads it from
llama.cpp's Pixtral projector instead, such as `mmproj-BF16.gguf` from
[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF):
its 277 tensors are the pack's encoder byte for byte, and a pack without the encoder takes pictures with it. F32 and F16
files load too, narrowed to BF16 (an F16 file has already lost the values past F16's range). Another projector type, a
quantized tensor or a shape the encoder does not run stops the start. The sidecar modes are refused. Pictures appear as
`[IMG]` tokens expanded by the server into the engine's rows. Without `--vision`, image requests are refused.

The encoder's weights wait in page-locked RAM (3.2 GiB). An encode works in the first card's forward buffers, which
nothing reads between forwards: 1,199 MiB of them at 262,144 positions in `tp`, against the 874 MiB the largest picture
(1540×1540, 3,080 rows) takes. Vision therefore leaves the experts' placement as it is, and `--expert-mode tp` with the
drafter starts at 262,144 with the same 454 MiB free on the tighter card. A start with smaller buffers (a short context)
takes the rest of an encode's memory beside them. A 432-row picture encodes in 0.34 s and the largest in 3.2 s. Two RTX
3090 at 270 W, `tp`, `--spec 8`, greedy, ABBA against a start without `--vision`: decode 179.7 against 178.9, 174.8
against 174.2 and 185.3 against 186.0 tok/s on three chat prompts, 157.9 against 158.5 tok/s after a 40,512-token prompt
and its cold read 3,100 against 3,108 tok/s; the replies are the same tokens.

## Residual refusal edit

The optional `--edit` flag loads an OpenUncensored safetensors residual edit. It does not rewrite the `.granite` file or the IQ3_XXS expert bytes. The edit is applied after each block's dense residual writer and is copied to both cards. `--edit-strength` accepts one value or three comma-separated values for the rank-3 basis; without it the file's own gains apply.

```sh
bin/granite --serve \
  --model /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  --edit /models/OpenUncensored/abliteration_edit.safetensors \
  --edit-strength 1.0 --gpu 1,0 --expert-mode tp --kv fp8 --spec 0 --max-context 262144
```

The edit loader accepts the rank-3, width-3072 file format for mixers 8 to 35. It verifies finite values and orthonormal bases before allocating the edit. Strength zero leaves all edit pointers disabled, which is the force-zero control. Strength values are limited to `[0, 2]`. A pack that carries its own `residual_edit` section in this format applies it, and `--edit` is then refused.

The projection's sums run in a fixed order, so a row holds the same bits in every run and in a window of any width: greedy replies repeat, and the drafter keeps the text of `--spec 0` with the edit on (12 of 12 turns, 156.8 against 213.4 tok/s).

The external edit is intentional. It keeps the source pack reusable and makes rollback a profile or command-line change. Record the edit hash with the pack hash in the experiment provenance.

How a strength is judged without a BF16 reference: [precision](../precision/mistral5.md#residual-edit).
