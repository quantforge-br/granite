# Nemotron Cascade 3 30B A3B

The [supported pack](../models/nemotron_h.md#pack) keeps the routed experts of a GGUF bit for bit, Q5_0 and Q5_1 blocks of 32 values, and
takes everything else from the BF16 release: Mamba-2's projections and the token embedding stay BF16; the shared expert, the
attention and the output head are rounded once to Q8_0 as ggml rounds them; norms, router and the recurrence's own vectors
are FP32.

## Arithmetic

- **Integer products** (experts, attention, head, the drafter's layers). A row is rounded once, in groups of 32 values under one
  FP32 scale: int8, or uint8 for an expert's down projection, whose input is a square. The sum of a unit's 32 products is an exact
  int32; times the two scales it enters the row's FP32 sum, unit after unit in the columns' order.
- **Mamba-2's projections** multiply BF16 rows by BF16 weights, two columns at a time in FP32. The convolution, the scan and its
  states are FP32. The step sizes, the decays and the group norms are computed in FP32.
- **Attention** keeps keys and values in FP16 and computes scores, softmax and sums in FP32.
- **The residual** is FP32 on both cards. A block's output is the sum of the two cards' parts, each rounded to FP16, added in one
  order on both.

A kernel gives a row bits that depend on its own input alone: not on its place in a window, on the rows beside it, on how many wrong
drafts came before it, or on how a prompt was cut into runs. A prompt's kernels compute what a window's do. The attention is the one
exception: the order in which it adds a prompt's positions depends on how many rows the run has.

## Kernel checks

`nemotron_h_kernels_parity` compares each kernel with an FP64 reference on the host, within the error its own rounding allows, and
checks bitwise that a row alone, in a window and in a prompt is the same: the products of the three unit formats and BF16, the
residual's updates and reads, the experts' plan and passes, the scan with rows left over from a window, the attention at the edges
of its tiles, and the drafter's kernels.

## Against BF16

`nemotron_h_quality` runs the texts of a base that llama.cpp's `llama-perplexity --kl-divergence-base` wrote, through the same prompts and
windows the engine serves, and gives KL(base || pack), the perplexity and the share of equal top tokens:

```sh
cmake -B build -DGRANITE_MODELS=nemotron_h -DBUILD_TESTING=ON && cmake --build build --target nemotron_h_quality
build/nemotron_h_quality model.granite base.kld rows.f32 --gpu 0,1
```

`--window` and `--wrong` cut the decoded half another way; the rows have to be the same bits. `--prompt` cuts the first half, and there the
rows may move by a rounding: the attention adds a prompt's positions in an order that depends on how many rows the prompt has.
