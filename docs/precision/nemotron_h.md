# Nemotron Cascade 3 30B A3B

The [supported pack](../models/nemotron_h.md#pack) keeps the routed experts of a GGUF bit for bit, Q5_0 and Q5_1 blocks of 32 values, and
takes everything else from the BF16 release: Mamba-2's projections and the token embedding stay BF16; the shared expert, the
attention and the output head are rounded once to Q8_0 as ggml rounds them; norms, router and the recurrence's own vectors
are FP32.

## Arithmetic

- **Integer products** (experts, attention, head, the drafter's layers). A row is rounded once, in groups of 32 values under one
  FP32 scale: int8, or uint8 for an expert's down projection, whose input is a square. The sum of a unit's 32 products is an exact
  int32; times the two scales it enters the row's FP32 sum, unit after unit in the columns' order.
- **Mamba-2's projections** are 11-bit values, which the cards make from the pack's BF16 at every start: the sign, three bits of the
  exponent and BF16's seven of the mantissa. A value of 2^-6 or more stays what it is, a smaller one is rounded to a multiple of 2^-13, and
  a projection with a value of 2 or more stops the start. Their rows are rounded to FP16, and two columns at a time enter an FP32 sum.
- **Mamba-2's recurrence**, its convolution, step sizes, decays, states and group norms, is computed in FP32.
- **Attention** keeps keys and values in FP16 and computes scores, softmax and sums in FP32.
- **The residual** is FP32 on both cards. A block's output is the sum of the two cards' parts, each rounded to FP16, added in one
  order on both.

A kernel gives a row bits that depend on its own input alone: not on its place in a window, on the rows beside it, on how many wrong
drafts came before it, or on how a prompt was cut into runs. A prompt's kernels compute what a window's do. The attention is the one
exception: the order in which it adds a prompt's positions depends on how many rows the run has.

## Kernel checks

`nemotron_h_kernels_parity` compares each kernel with an FP64 reference on the host, within the error its own rounding allows, and
checks bitwise that a row alone, in a window and in a prompt is the same: the products of the three unit formats, of
Mamba's 11-bit values and of BF16, the residual's updates and reads, the router's scores, the experts' plan and passes, the scan with rows
left over from a window, the attention at the edges of its tiles, and the drafter's kernels. The 11-bit values themselves are compared with
ones that the host rounds.

## Against BF16

`nemotron_h_quality` runs the texts of a base that llama.cpp's `llama-perplexity --kl-divergence-base` wrote, through the same prompts and
windows the engine serves, and gives KL(base || pack), the perplexity and the share of equal top tokens:

```sh
cmake -B build -DGRANITE_MODELS=nemotron_h -DBUILD_TESTING=ON && cmake --build build --target nemotron_h_quality
build/nemotron_h_quality model.granite base.kld rows.f32 --gpu 0,1
```

`--window` and `--wrong` cut the decoded half another way; the rows have to be the same bits. `--prompt` cuts the first half, and there the
rows may move by a rounding: the attention adds a prompt's positions in an order that depends on how many rows the prompt has.

The pack of the [LayerFit experts](../models/nemotron_h.md#pack) over 72 windows of 1,024 tokens, whose second halves are scored. Intervals
(95%) resample whole windows. `Assistant` holds the replies of agent conversations, not the turns around them. BF16's perplexity is
llama.cpp's own, since the [base stops 16 nats under the largest logit](quality.md#the-bf16-reference); in the conversations that also
cuts tokens which do not count, and only a lower limit is known.

| Text | Rows | KL(BF16 \|\| pack) | Perplexity, BF16 → pack | Same top-1 |
|---|---:|---:|---:|---:|
| All | 29,821 | 0.0186 [0.0155, 0.0220] | at least 4.383 → 4.392 | 95.2% |
| Assistant | 5,293 | 0.0096 [0.0083, 0.0111] | at least 3.721 → 3.740 | 96.4% |
| English | 6,132 | 0.0339 [0.0254, 0.0439] | 6.816 → 6.800 | 92.9% |
| Portuguese | 6,132 | 0.0239 [0.0193, 0.0284] | 6.524 → 6.541 | 93.6% |
| Go | 6,132 | 0.0100 [0.0074, 0.0131] | 2.681 → 2.681 | 97.2% |
| Python | 6,132 | 0.0144 [0.0107, 0.0184] | 3.566 → 3.585 | 95.9% |

Mamba's 11-bit values take nothing measurable: against BF16 ones, on the same rows, the loss moves by +0.0001 [-0.0007, 0.0010].

With BF16 ones, llama.cpp with the same formats, on the same rows, loses 0.0015 [0.0002, 0.0033] more, and against llama.cpp on the
pack's very weights the engine moves the output by 0.0079 [0.0067, 0.0093]. The likely reason that it is not zero is that a rounding can
change which experts a token takes: over all the tokens of these texts llama.cpp moves by 0.025 when it only takes four texts a batch,
and the engine is 0.028 from it.
