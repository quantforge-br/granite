# Hy4.1-flash

The [supported pack](../models/hy_v4_flash.md#pack) keeps every block of ISTA-DASLab's GSQ-RCO IQ2_XXS GGUF, and its BF16 tensors
as they are. The quantization is a strong one, 2.25 bits a weight on average with 27 of the 123 expert matrices at one bit, and
what it loses against the release is most of what this page measures.

## Arithmetic

- **Integer products** (experts, attention's gate, query and output, shared expert, head). A row is rounded once, in groups of 32
  values under one FP32 scale. A unit's 32 products are an exact int32; times the two scales they enter the row's FP32 sum.
  The experts' rows of a prompt have one scale for 128 values: four units' products, each times its block's own small integer,
  add up exactly before they become a float.
- **BF16 matrices** multiply BF16 rows in FP32 sums.
- **The caches** hold a position's 512 latent values as int8 under eight FP16 scales, and its 64 turned values in BF16. A head's
  query is rounded the same way in the latents' space. Scores and softmax are FP32; the weighted sum of the latents has FP16
  weights and an FP32 sum.
- **The indexer** scores pools in FP32 from int8 key and query codes with per-block scales, and a tie goes to the lowest
  position.
- **The streams** are FP32 on both cards. A block's output is the sum of the two cards' parts, each rounded to FP16, added in one
  order on both. The router's scores are FP32; a tie goes to the expert of the lowest number.

- **Pictures.** The encoder takes the projector's weights as the pack has them and computes in FP32 on the CPU. Its rows enter the
  streams in FP32, and from there on a picture's row is rounded as a text's.

A window's kernel gives a row bits that depend on its own input alone: not on its place in the window, on the rows beside it, or on how many
wrong drafts came before it. A prompt's kernels compute the same with sums in another order, and there a sparse layer's row
depends on the group of four that it is in.

## Kernel checks

Three tests compare each kernel with an FP64 reference on the host, within the error its own rounding allows, and check bitwise that a row
alone and in a window is the same: `hy_v4_flash_kernels_parity` (a window's), `hy_v4_flash_prompts_parity` (a prompt's) and
`hy_v4_flash_draft_parity` (the drafter's). `--small` cuts the sizes for a run under `compute-sanitizer`.

`hy_v4_flash_vision_test` compares the size a picture is scaled to and the positions of a text with pictures with what the release's
processor gives for the same sizes and tokens.

The encoder's rows are 0.3% to 0.9% (relative RMS) from llama.cpp's on five pictures from 8 to 3,120 rows.

## Against the same weights in FP32

`tests/model/hy_v4_flash_reference.py` computes the model from the GGUF with numpy in FP32. It is slow and stays a test:

```sh
python3 tests/model/hy_v4_flash_reference.py IQ2_XXS.gguf ENGRAM.gguf IDS OUT --keep '^streams'
```

A sublayer's own error is what it adds to the streams against the reference given the engine's streams before it, over the 512
rows of a text, beside what the formats above cause when the reference itself rounds as they do (relative RMS, a layer's median):

| | Engine | Its formats, simulated |
| --- | ---: | ---: |
| Attention, 42 layers | 0.56% to 1.76% | 0.55% to 1.77% |
| Experts, 37 measured layers | 0.78% to 1.42% | 0.78% to 1.42% |
| Experts of the last layer, which has a window's rows alone | 0.82% | 0.84% |

With one scale for 32 values in a prompt too, the experts would be at 0.72% to 1.10%. The wider one moves the loss against BF16 by less
than its measurement resolves.

The port set itself a limit of 1% a sublayer, and the int8 formats do not meet it: the attention is over it in 22 of 42 layers, the
experts in 27 of the 38 measured (in 5 with one scale for 32 values). What decides about a format here is the loss against BF16.

`--kv basinkv` keeps the sparse cache's resident prefix on the cards and its suffix in mapped, pinned host memory. The model
guide gives the resident and pinned sizes ([memory](../models/hy_v4_flash.md#memory-and-speed)); `hy_v4_flash_prompts_parity`
also runs a prompt across the boundary and checks that the mapped suffix gives bitwise the attention output of a wholly
resident cache.

In 2% of the rows of a layer the engine takes another expert than the reference for the last of the 16 places. The two are then
less than 0.001 apart in the router's score, and the block's output moves by 7% (median; 24% at most).

The model carries small errors far, and not in the same rows for two engines. With the embeddings moved by 0.1% of their RMS, the
reference against itself ends the last layer 5% off, at a KL divergence of 0.020 and 95.7% of equal top tokens; llama.cpp's
streams end 8% off, this engine's 9%. So logits do not tell a wrong kernel from a rounded one here: the sublayers do, and the loss
against BF16.

**In conversations** (English, Portuguese and code, 2,044 rows of replies) the engine's logits are at a mean KL of 0.0030 from the
reference's, with 98.14% of equal top tokens.

**After a picture**, the logits are as near the reference as after text. Greedy replies to seven pictures, 48 by 40 to 2048 by 1536
pixels, against the replies to the same questions with the picture's content as text:

| | Rows | Mean KL | Same top token |
| --- | ---: | ---: | ---: |
| Pictures | 1,199 | 0.0020 | 99.42% |
| The content as text | 890 | 0.0025 | 99.10% |
| Pictures, the reference with a text's positions | 979 | 0.0872 | 97.55% |

The 95% interval of the difference between pictures and text is -0.0040 to 0.0020. The last row is the control: a wrong position would
show. A picture's rows get no n-grams, in the engine and in the reference, as in the release.

## Against BF16

`hy_v4_flash_quality` runs the texts of a base that llama.cpp's `llama-perplexity --kl-divergence-base` wrote, through the same prompts and
windows the engine serves, and gives KL(base || pack), the perplexity and the share of equal top tokens:

```sh
cmake -B build -DGRANITE_MODELS=hy_v4_flash -DBUILD_TESTING=ON && cmake --build build --target hy_v4_flash_quality
build/hy_v4_flash_quality model.granite base.kld rows.f32 --engram Hy4.1-flash-Engram-BF16.gguf --gpu 0,1
```

`--window` and `--wrong` cut the decoded half another way; the rows have to be the same bits.

Over 100 texts of WikiText-2 (25,500 rows, 512 tokens a text, no chat template):

| | BF16 | This engine and pack |
| --- | ---: | ---: |
| Perplexity | 32.71 ± 0.92 | 39.49 |
| KL(BF16 \|\| pack), nats: mean, median | | 0.848 ± 0.064, 0.176 |
| Same top token | | 72.08% |

BF16's perplexity is the one that llama.cpp measured while it wrote the base, as the page of the dataset (`jabbatheduck/basalt-kld`) gives
it. The file itself gives 31.74: it keeps no log-probability more than 16 below a row's largest logit, and 366 of the rows are there.

This is what the weights lose, not the engine: on the first 8 texts (2,040 rows) the same weights in FP32 are at 0.941 and 72.99%,
and the engine at 0.880 and 72.89%, -0.061 ± 0.055 apart in pairs (95% over the texts). The mean is far above the median because a
few rows move a lot.
