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
- A prompt of 256 rows or more crosses the layers in two stages with nothing on the link inside a layer. The two
  shares' parts are rounded to FP16 and added as the link would have added them, so a staged prompt leaves the bits
  tensor parallelism leaves over the same pieces.

Both cards end every layer with the same bits of the residual, which `--diag-tp-check` compares. The picks drawn from
each card's list of its half of the vocabulary are the picks a whole row gives, bit for bit, and so are the entries of
the drafter's block that the second card sends back.

A window's row holds the same bits at any width of the window, and a tree window's row those of the same row in a window
whose rows are its path. A prompt's rows depend on where the prompt was cut into pieces or turns: the attention adds its
positions in another order, which moves a sum's last bit, and the int8 rounding widens that
([its size](#validation)).

## Validation

The original model is public in BF16 (`meta-models/Muse-Glimmer-1.5-30B`), but no reference has been made from it here,
so the loss against BF16 is not measured. The reference below is the 4-bit checkpoint run in exact arithmetic, scored
teacher-forced:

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

The replies are the INT4 release's, so their loss measures the two quantizations' distance and not the GGUF's quality.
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
