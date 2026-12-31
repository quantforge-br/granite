# Muse Glimmer 1.5 30B INT4

The [pack](../models/muse_glimmer.md#pack) holds the release's bits. Each projection is 4-bit codes in groups of 256
columns with an FP16 scale and offset per group, the token embedding is 4-bit codes row by row with its group scales
and offsets, and the norms are F32. The converter requantizes nothing.

The model was trained with its inference arithmetic, and the engine runs that arithmetic:

- The products are integer products on the 4-bit tensor cores, exact per group.
- A product's input is rounded to int8 by its token's largest magnitude.
- A global layer keeps a position's keys and values as 4-bit cells in groups of 32.
- A sliding layer keeps a ring of its last 2,048 positions in FP16.

The key and value cache has that one form. The other pack, from a GGUF, has its own arithmetic:
[GSQ-RCO IQ3_S](#gsq-rco-iq3_s).

## Two cards

The model always runs on [two cards](../models/muse_glimmer.md#two-cards). What that changes:

- A projection back to the residual is each card's part of the rows. The cards add their parts twice a layer, each
  part rounded to FP16 as it crosses the link.
- A card holds half of such a projection's input row and rounds its half to int8 by that half's own largest magnitude,
  a step no coarser than the whole row's.
- A piece of a longer prompt runs whole layers on one card, with no sum on the link. The two shares' parts are rounded to
  FP16 and added as the link would have added them, so it leaves the bits tensor parallelism leaves over the same pieces.

Both cards end every layer with the same bits of the residual, which `--diag-tp-check` compares. The picks drawn from
each card's list of its half of the vocabulary are the picks a whole row gives, bit for bit, and so are the entries of
the drafter's block that the second card sends back.

A window's row holds the same bits at any width of the window, and a tree window's row those of the same row in a window
whose rows are its path. A prompt's rows depend on its length and on where a conversation cut it into turns: the
attention then adds its positions in another order, which moves a sum's last bit, and the int8 rounding widens that
([its size](#validation)). They do not depend on which of the [two ways](../models/muse_glimmer.md#two-cards) the cards
read it.

## Validation

What the pack loses against the original model in BF16 is measured [below](#against-bf16). The reference here is the
4-bit checkpoint run in exact arithmetic, scored teacher-forced:

| Rows | Same likeliest token | Mean KL divergence |
|---|---:|---:|
| 7,474 rows of short replies | 93.4% | 0.034 |
| 4,151 rows of one long reply | 89.4% | 0.20 |

Two runs of the reference with different arithmetic differ from each other by as much.

Two engines that cut the same prompts into other pieces agree on 94% of the likeliest tokens. Over 184,200 rows of real
text, 300 to 38,000 positions deep, their mean log probability differs by 0.0001 ± 0.0007: a cut moves a row and costs
nothing.

`muse_glimmer_kernels_parity` checks the kernels against host references and that a row holds the same bits alone, in
a window and in a chunk:

- the int8 rounding against the same FP32 steps on the host, bitwise;
- the 4-bit products against the host's integer dots in the kernel's FP32 order, bitwise, and in FP64;
- the embedding rows and the residual norm against FP64, the int8 values within half a step of the reference;
- the heads' norm, scale and rotation against FP64, the ring's FP16 rows, and the cells' codes within half a step of
  the reference, of 4 bits and of 8;
- the attention over the ring and over the cells against FP64, across the ring's wrap, and for a prompt's pieces over a
  long cache;
- a tree window's rows against a window of their path, and the caches a kept path leaves.

## Against BF16

`muse_glimmer_quality` runs the texts of a base that llama.cpp's `llama-perplexity --kl-divergence-base` wrote, through the
same prompts and windows the engine serves, and gives KL(base || pack), the perplexity and the share of equal top tokens:

```sh
cmake -B build -DGRANITE_MODELS=muse_glimmer -DBUILD_TESTING=ON && cmake --build build --target muse_glimmer_quality
build/muse_glimmer_quality model.granite base.kld rows.f32 --gpu 0,1
```

`--window` and `--wrong` cut the decoded half another way; the rows have to be the same bits. `--prompt` cuts the first
half, and there the rows move ([validation](#validation)).

Both packs against the [BF16 base](quality.md#the-bf16-reference) of `meta-models/Muse-Glimmer-1.5-30B`: 120 windows of
1,024 tokens, the first 512 a prompt, then 511 scored in windows of 16, without the drafter. The loss is the negative log
probability of the text's own token, pack minus BF16, in nats a token. Intervals (95%) resample whole windows within each
text. `Agent` holds the assistant's tokens of 24 conversations in the chat template, not the turns around them: 10,855 of
the 12,264 rows scored there.

| Text | Rows | Perplexity, BF16 | INT4 | IQ3_S | Loss, INT4 | Loss, IQ3_S |
|---|---:|---:|---:|---:|---:|---:|
| English | 8,176 | 5.342 | 5.546 | 5.738 | 0.037 [0.022, 0.054] | 0.071 [0.042, 0.105] |
| Portuguese | 8,176 | 5.148 | 5.319 | 5.517 | 0.033 [0.023, 0.043] | 0.069 [0.052, 0.087] |
| Go | 8,176 | 2.110 | 2.177 | 2.222 | 0.031 [0.020, 0.045] | 0.052 [0.034, 0.074] |
| Python | 24,528 | 2.545 | 2.755 | 2.969 | 0.079 [0.063, 0.096] | 0.154 [0.129, 0.179] |
| Agent | 10,855 | 2.701 | 2.760 | 2.793 | 0.021 [0.013, 0.030] | 0.033 [0.026, 0.041] |
| Mean of the five texts | 59,911 | | | | 0.040 [0.035, 0.047] | 0.076 [0.066, 0.086] |

| Text | KL(BF16 \|\| INT4) | KL(BF16 \|\| IQ3_S) | Same top-1, INT4 | IQ3_S |
|---|---:|---:|---:|---:|
| English | 0.072 [0.059, 0.089] | 0.098 [0.075, 0.124] | 90.8% | 89.9% |
| Portuguese | 0.070 [0.062, 0.077] | 0.086 [0.075, 0.097] | 89.9% | 88.9% |
| Go | 0.053 [0.040, 0.067] | 0.063 [0.045, 0.084] | 94.2% | 94.1% |
| Python | 0.125 [0.109, 0.142] | 0.170 [0.148, 0.193] | 90.5% | 89.3% |
| Agent | 0.047 [0.037, 0.058] | 0.046 [0.038, 0.055] | 92.6% | 92.5% |
| Mean of the five texts | 0.073 [0.068, 0.079] | 0.093 [0.085, 0.101] | 91.6% | 90.9% |

- **The INT4 pack** was trained for its 4 bits, so its KL is a distance from BF16 and not only a loss. The text's own
  tokens say that it does lose, in every text.
- **IQ3_S loses more than INT4** in every text, by 0.045 [0.038, 0.052] a token over all the rows. The KL alone does not
  tell the two apart in Go and in the agent's replies.
- **The measure's own variation.** The cards in the other order give the same bits, and so do other decode windows, over
  12 texts. Prompts cut every 200 rows move a text's mean loss by up to 0.004, less than any difference between the packs.
- **Not covered:** the rows stand at positions 512 to 1,022, so nothing here speaks of long contexts.

## GSQ-RCO IQ3_S

The [pack](../models/muse_glimmer.md#gsq-rco-iq3_s) holds the GGUF's blocks bit for bit, and its products use the exact
weights, but for a prompt's columns apart, whose weights are the nearest FP16 values. What the engine rounds is the
inputs and the caches, and each form was chosen by what it costs against the same weights in FP32, scored
teacher-forced on 2,053 rows of eight short replies:

| Rounding | Mean KL divergence | Same likeliest token |
| --- | ---: | ---: |
| inputs, int8 with a scale every 128 values | 0.00142 | 98.8% |
| inputs, int8 with a scale every 256 values | 0.00223 | 98.7% |
| **inputs, int8 in two levels (32 within 256)** | 0.00051 | 99.4% |
| global keys and values, 4 bits in groups of 32 | 0.00580 | 97.4% |
| **global keys and values, int8 in groups of 32** | 0.00008 | 99.9% |

A prompt's form, 64 columns in FP16 and the others int8 with a scale every 128, was scored in the engine, caches
included, on 3,195 rows of seven documents against the same weights in exact arithmetic: 0.00046 ± 0.00005 and 99.3%
with every row read that way, 0.00066 ± 0.00004 and 99.1% with every row in two levels.

The replies are the INT4 release's, so their loss measures the two quantizations' distance and not the GGUF's quality,
which is measured [against BF16](#against-bf16).
In FP32 the GGUF's weights give them a loss of 0.2799 a token and agree on 91.2% of the tokens; the engine gives 0.2793
and 91.3%. With the 4-bit cache it gave 0.2836 and 90.8%.

Ten codes at even depths of a prompt of 200,346 tokens of documents and sources were all recalled, and so were
ten in one of 950,346.

`muse_glimmer_iq_parity` checks, for each of the thirteen types, the products over packed blocks against an FP64
product over weights that a separate host decoder reads from the same blocks, a row's bits alone and in a longer call,
the two-level rounding within half a step, and the norms, gates and embedding rows. It repeats them with columns apart,
against the FP16 values the products read. `test_gguf_muse_glimmer.py` checks that an order keeps every bit of a tile
and is the one the kernels read, and that a matrix names the columns that stand out.

## Drafter

The pack's [drafter](../models/muse_glimmer-drafting.md) has 4-bit projections trained over floating point rows, so
their inputs are rounded to 16 bits and multiplied as four 4-bit planes. Its small BF16 projections run on the BF16
tensor cores.

The model verifies the drafts in its next window, so a draft changes the speed and never what the text is drawn from.
A sampled request with `top_k` up to 64 and no `seed` keeps a drawn draft with probability min(1, p / q), where p is
the model's chance of it and q the selector's, and draws from what is left of p otherwise: every token has the model's
distribution. A request with a `seed`, a greedy one or one with a wider list keeps the drafter's best guesses and the
model's own draws, so the same seed gives the same reply whatever the windows were.

## KV in RAM

[`--kv basinkv`](../models/muse_glimmer.md#kv-in-ram) is exact. `muse_glimmer_basinkv_parity` checks it bitwise for cells
of 4 bits and of bytes: a chunk through segments of host memory against the cache on the card, for one split and several.

## Images

The [vision tower](../models/muse_glimmer.md#images) reads the projector's 4-bit and int8 weights as the release's
bits and runs BF16 products with an FP32 residual. Against the release in FP32 its rows agree to a cosine of 0.992 to
0.9995. The release's own BF16 run agrees less, 0.977 to 0.998, because a few channels of the last layers reach 2e5.

## Residual edit

The [edit](../models/muse_glimmer.md#residual-refusal-edit) is loaded at run time and projected out of the attention
and MLP updates before the post-residual norm. It leaves the INT4 pack as it is, and strength zero is the baseline. For
a short comparison, run the `conv`, `struct` and `prose` fixtures with the base, zero, `0.75`, `1.0` and `1.15`, at
`--spec 0`, seed 42 and a 16k prefill.

For INT4, `muse_glimmer_kernels_parity --edit-full` checks the linked norm against FP64 and the single-block
implementation at every window width, including downstream products at tile boundaries. `--edit-check` runs the
short norm checks. Both tests replay edited graphs with changing exchange counts at widths seven and nine.
`--edit-bench` times dense and mixed updates on one card with a loopback peer. Verify actual peer traffic and
session graphs separately on both cards.

The optional `muse_glimmer_run_edit_rx` target also tests a late receive. On a card with mapped host memory
and an independent copy engine, run the command below with asynchronous launches enabled. The target needs
the CUDA driver library and GNU `timeout`. Its process limit covers a stalled launch as well as the wait itself.

```bash
CUDA_VISIBLE_DEVICES=0 cmake --build build --target muse_glimmer_run_edit_rx
```

An independent stream reads the old count while the graph is running, copies the new share, then signals the
receiver. The test checks every residual on two replays at each of widths seven and nine. This single-card
test isolates the receive ordering. Use two cards to check the real transport.
