# Inkling 2 Mini precision

Where Inkling 2 Mini rounds and how its output compares. Method: [quality](quality.md). Guide: [Inkling 2 Mini](../models/inkling2.md).

## Summary

- **Against the reference:** on one RTX 3090 the pack scores mean KLD 0.00289 and top-1 97.76% over 100 chunks; tensor
  parallel on two, 0.00286 and 97.79% ([below](#against-the-reference)).
- **The reference is not a true BF16 model.** No BF16 checkpoint exists: the release ships its routed experts in NVFP4 and
  MXFP8. The base is the official release with its experts dequantized to BF16, so its KLD is not comparable with KLDs
  measured against a true BF16 model.
- **The experts are the release's bits.** Layers 0 to 19 keep the release's NVFP4 codes and scales as they are.
- **Drafting does not change output.** Greedy drafted decoding gives plain decoding's tokens.

## Weights

The pack, from the official release ([guide](../models/inkling2.md#pack)). Every rounding stored in the pack is deterministic
and runs once in the converter; the output head, a Q6_K token embedding and the DSpark drafter's projections round as they
load.

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Routed experts, layers 0 to 19 | NVFP4 (E2M1, an E4M3 scale per 16 values, an FP32 scale per matrix) | bit for bit; the FP32 scale is the release's amax over its denominator, rounded once |
| Routed experts, layers 20 to 23 | Q8_0 | the release's MXFP8 values (E4M3, a UE8M0 scale per 32) rounded to Q8_0 by ggml's reference rounding (0.54% RMS error) |
| Attention, gate, short-convolution and output projections | Q8_0 | ggml's reference rounding of the BF16 values |
| Output head | BF16 | as stored; the engine rounds it to Q8_0 as it loads |
| Token embedding | BF16, in page-locked RAM | as stored |
| Norms, attention-residual queries, router, biases, convolution taps, relative tables, clip scales | F32 | as stored |
| Loop controllers | BF16 | as stored |
| Vision encoder and projector | BF16 | as stored |
| DSpark drafter | BF16 in the file; projections rounded to Q8_0 as they load | drafting only: cannot change output |

The release marks NVFP4 activation quantization as required (its own serving runs W4A4); transformers and llama.cpp run
dequantized weights, and so does the reference.

Formats upstream measured for layers 20 to 23 over 20 chunks: Q8_0 of the MXFP8 values 0.00256 KLD, NVFP4 0.00431. Keeping attention in
BF16 instead of Q8_0 scored 0.00218 for 1.2 GB more reads a token; it was not taken.

## Where each stage rounds

| Stage | Format | Arithmetic |
| --- | --- | --- |
| Routed experts | NVFP4, Q8_0 | decode: q8_1 activations, fp32 sums; experts in RAM on the CPU: Q8_0 activations, fp32 sums, the card's softcapped SwiGLU (the sigmoid on the raw gate); prompt chunks: fp16 activations and fp32 sums for NVFP4, whose weights are exact in fp16 without their matrix's scale, MMQ (int8 mma, q8_1 activations) for Q8_0 and for any layer when experts are in RAM; each matrix's FP32 scale applied after |
| Q8_0 projections, head | Q8_0 | q8_1 activations (decode); MMQ (prompt); fp32 logits, softcap 30 |
| A GGUF's Q4_K to Q6_K and IQ4_XS projections and head | as stored (decode); Q8_0 (prompt, output projection) | q8_1 activations, exact int32 sums a block of 256 columns, fp32 between blocks |
| A GGUF's experts in tiles (IQ1_S to IQ3_S, IQ4_NL, Q2_0) | as stored | decode: q8_1 activations, int32 sums a block; prompt: fp16 tensor cores, fp32 sums |
| Router | F32 | fp32 sigmoid, top 8 |
| Attention-residual mixes, controllers, norms | F32, BF16 weights | fp32 |
| Attention caches | fp16 (`--kv fp8`: E4M3, unit scale; `--kv int8`: int8, an fp16 scale per 64 values) | decode and prompt: fp16 tensor cores (probabilities rounded to fp16), fp32 accumulation and softmax |
| Short-convolution state | fp32 | fp32 |

A decode row's arithmetic does not depend on how many rows share its window. Prompt chunks round differently from decoded rows.
On two cards ([tensor parallelism](../models/inkling2.md#two-cards)) each card sums its half of every routed expert's
intermediate and, in a decode window, the output projection over its heads' 1,536 input columns (fp32); each pair of sums
is added the first card's first. Everything else rounds as on one card.

A decode row sums its keys in slices of whole 32-key chunks: a chunk a slice up to 61 chunks, then at most 61 slices
(window layers, 1,024 keys, always take a chunk a slice). Each slice keeps its own fp32 maximum and sums and rounds its
probabilities to fp16 for the tensor cores; the slices merge with the sink in fp32, in order. The slicing follows the
row's own key count only. Slicing a long row differently moves its output by about 2e-4 of its largest value, the
size of its error against a double-precision sum (2e-4 relative over 243,000 keys). The quality gate's 512-token chunks
never reach a slice of more than one chunk, so the gate does not see how long rows are sliced: check long prompts with
greedy streams.

A prompt row on a full layer splits its keys once they span 128 chunks of 32 (position 4,064 on): five parts of whole
chunks, part j of its t chunks [j t / 5, (j + 1) t / 5). Each part keeps its own fp32 maximum and sum; the parts merge
with the sink in fp32, in order. The split follows the row's position only, so a row's output does not depend on the
chunk or the card's share it falls in; window layers and earlier rows do not split. Splitting moves a long row's output
by up to 4e-4 of its largest value, the size of its error against a double-precision sum (3e-4 to 5e-4 relative at 128K
and 252K keys, either way). The quality gate's 512-token chunks never reach a split row either.

The prompt path's NVFP4 experts take fp16 activations, or MMQ's q8_1 ones when experts are in RAM. Upstream ran them on
Blackwell's FP4 block-scaled tensor cores, which sm_86 does not have; over 20 chunks it measured one FP4 term per activation
(the release's W4A4) at 0.00407 KLD, two terms at 0.00264 and MMQ at 0.00252.

## Attention caches

- **`--kv fp16` (default):** keys and values as fp16.
- **`--kv fp8`:** E4M3 codes with a unit scale. Keys are L2-clipped and values RMS-normed by construction, so they fit E4M3's
  range without a scale. It halves a position's bytes.
- **`--kv int8`:** int8 codes with an fp16 scale per group of 64 values of a head, about half a position's fp16 bytes.

## Against the reference

The base: the official release with its routed experts dequantized to BF16 (llama.cpp 29b52d398, `convert_hf_to_gguf
--outtype bf16`), through `llama-perplexity`, wikitext-2, 100 chunks of 512; `inkling2-bf16-base.kld`. Upstream's base
(`-b 8192 -ub 8192`) has PPL 7.0714. transformers' implementation on the CPU agrees with it (chunks 0 and 1: KLD 0.0017 and 0.0019, top-1 98.4% and
97.7%).

| Run | Mean KLD | Top-1 | PPL |
| --- | ---: | ---: | ---: |
| 100 chunks, one RTX 3090, against a base made the same way on that machine | 0.00289 | 97.76% | 7.0758 (base 7.0655) |
| the same, tensor parallel on two RTX 3090s | 0.00286 | 97.79% | 7.0719 (base 7.0655) |
| the same, Unsloth's UD-Q4_K_XL GGUF ([GGUF](../models/inkling2.md#gguf)): the pack's bytes with a Q8_0 token embedding | 0.00309 | 97.68% | 7.0762 (base 7.0655) |
| the same, abenzerps' GSQ-RCO IQ4_XS GGUF: experts requantized to IQ3_XXS to IQ4_XS gate/up, IQ4_NL and MXFP4 down | 0.01828 | 94.32% | 7.1738 (base 7.0655) |
| the same, GSQ-RCO IQ3_XS: IQ2_XS to IQ3_XXS gate/up, Q2_0, IQ4_NL and MXFP4 down, Q6_K head | 0.05581 | 90.13% | 7.3359 (base 7.0655) |
| tensor parallel, `--kv int8`, against `jesdga/basalt-kld-bases`' file of the same base: the pack, its NVFP4 experts on the general kernels | 0.00345 | 97.57% | 7.0680 (base 7.0633) |
| the same, its NVFP4 experts in tiles | 0.00334 | 97.64% | 7.0719 |
| the same, ISTA-DASLab's GSQ-RCO IQ3_S: IQ1_S to IQ3_S gate/up, IQ4_NL and Q2_0 down, Q4_K to Q6_K dense rows | 0.03978 | 91.80% | 7.2770 (base 7.0633) |
| upstream, 100 chunks, `--kv fp16` | 0.00305 | 97.76% | 7.0695 (base 7.0633 over the scored rows) |
| upstream, 20 chunks (the quick gate) | 0.00264 | 97.80% | 7.6642 (base 7.6534) |
| upstream, 90 chunks, RTX 5060 Ti alone, 1,047 experts in RAM on the CPU | 0.00298 | 97.70% | |
| upstream, the same 90 chunks, the whole model on the card | 0.00304 | 97.76% | |

llama.cpp's `llama-perplexity` (253671d) scores the GSQ-RCO files 0.01819 and 0.05577, top-1 94.40% and 90.09%, against
the same base: what they lose is in the files' weights, not in granite's kernels. Tensor parallel on two RTX 3090s,
granite scores them 0.01807 and 0.05556, top-1 94.31% and 90.01%.

The upstream rows are Basalt's before the fork, with the FP4 prompt path: an RTX 5090 at 400 W with the whole model on the
card unless the row says otherwise. On the 5060 Ti the CPU computes the experts in RAM (a Ryzen 9 9950X, AVX-512).

## Drafting

The DSpark drafter only proposes; the target checks every draft, and a decode row rounds the same in any window. Greedy output
with drafting equals plain greedy output (prose, struct and conversation, after short and 16K-token prompts, and a
2,405-token prompt checked; prose with the GGUF and Unsloth's DSpark GGUF as `--drafter`).
