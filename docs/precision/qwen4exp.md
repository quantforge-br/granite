# Qwen4-35B-A3B

The [hybrid pack](../models/qwen4exp.md#gsq-rco-iq3_s) preserves every gate, up and down quantization block
of the 40 target layers, 256 experts each. Gate and up use the same format in a layer, one of IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. Down uses IQ2_S, IQ3_XXS or IQ3_S. The original Q8_0 n-gram table is
read directly. The other weights come from Basalt, including its int8 dense projections and head, Q8_0
embedding and FP8 hyper-connections. The attention cache uses int8. `--kv basinkv` moves part of it to pinned RAM and
keeps the same rows, scales, selections and attention order: `qwen4exp_basinkv_parity` checks prompt and decode
attention through it bit for bit against the resident cache, including eviction, CUDA graph replay and rewritten tails.

## Validation on two RTX 3090 cards at 270 W each

A paired teacher-forced comparison used the same 293 token windows and 154,876 next-token predictions.
The reference was llama.cpp reading ISTA-DASLab IQ3_S and the Q8_0 table. Granite scored each token in
two-card decode with drafting off. A positive change in perplexity means a higher loss for Granite.

| Corpus | Predictions | Log perplexity ratio × 100 | 95% interval |
|---|---:|---:|---:|
| English | 11,175 | +0.415 | −0.223 to +1.049 |
| Danish | 13,917 | −0.017 | −0.984 to +1.007 |
| Code | 9,658 | +0.277 | −0.919 to +1.215 |
| Go | 30,690 | +0.408 | +0.187 to +0.630 |
| Brazilian Portuguese | 89,436 | +0.379 | +0.159 to +0.599 |

The pooled perplexity change was +0.346% (95% interval +0.161% to +0.530%, 10,000 paired window
resamples, seed 0). Top-1 agreement was 91.57%. The upper bound exceeded +0.5% for every individual
corpus. The strict per-corpus test failed. This measures the combined effect of the hybrid weights and
the different execution paths. It does not cover long-prompt prefill. The loss against BF16 is
[measured apart](#against-the-bf16-release).

Run the converter tests with `python3 -m unittest discover -s tools/convert`. With testing enabled,
`qwen4exp_gsq_moe_parity` compares every gate/up and down format at both row widths with CPU dequantization and
checks exact agreement across group sizes 1 through 8 and for a plan with more groups than block rows.
`qwen4exp_ple_parity` covers both table formats.
`qwen4exp_gsq_prompt_parity` compares the prompt path's products in every format and both shapes with CPU
dequantization over partial and full tiles, and checks exact agreement across the order of an expert's entries and
between a row's copied activation blocks and the pairs rounded one by one. Run `qwen4exp_pack_test PACK` on the
converted file. The short-row kernel and the original warp kernel also agreed on all 768 greedy IDs from
`tools/greedy_identity.py` with 256 tokens per fixture, TP2, int8 KV and DFlash 2 at window 8.

## Int4 experts in groups of 32

The [AutoRound W4G32 pack](../models/qwen4exp.md#autoround-w4g32) holds the checkpoint's codes and scales unchanged and
shares every other section with the GSQ-RCO pack, so the two compare experts and nothing else. Both scored the same 96
windows (512 tokens of prompt, then 512 scored) on two cards with drafting off, 49,152 predictions. A negative change
means a lower loss for W4G32.

| Corpus | Predictions | Perplexity, IQ3_S | W4G32 | Log perplexity ratio × 100 | 95% interval |
|---|---:|---:|---:|---:|---:|
| English | 12,288 | 2.467 | 2.424 | −1.765 | −2.591 to −0.932 |
| Brazilian Portuguese | 12,288 | 5.023 | 4.951 | −1.444 | −2.640 to −0.256 |
| Go | 12,288 | 1.791 | 1.781 | −0.533 | −2.084 to +0.691 |
| Python | 12,288 | 2.039 | 2.036 | −0.137 | −0.987 to +0.773 |
| All | 49,152 | 2.593 | 2.568 | −0.970 | −1.541 to −0.424 |

The gain is clear in prose and within noise in code. A 500,000-token prompt with four facts at 3%, 35%, 68% and 96% of
its depth gave all four back.

`qwen4exp_w4_experts_parity` compares the kernels at both widths with a CPU reference in double precision, within the
bound of their own rounding, and checks exact agreement for any number of entries beside a row, any number of groups, a
replayed CUDA graph and any neighbours in a prompt chunk. Its `--bench` times them. Compute Sanitizer reported no errors
in memcheck, initcheck, synccheck or racecheck. Greedy output with `--spec 8` matched `--spec 0` token for token on one
card and on two.

## Against the BF16 release

Both packs against the [BF16 base](quality.md#the-bf16-reference) of each corpus: 24 windows of 1,024 tokens, the first
512 a prompt, then 511 scored one token a window on two cards with int8 KV and drafting off. 49,056 rows a pack.

| Corpus | Perplexity, BF16 | IQ3_S | W4G32 | Mean KLD, IQ3_S | W4G32 | Same top-1, IQ3_S | W4G32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| English | 2.4228 | 2.4682 | 2.4252 | 0.0765 | 0.0389 | 92.94% | 94.75% |
| Brazilian Portuguese | 4.5638 | 4.6010 | 4.5692 | 0.1022 | 0.0604 | 88.36% | 91.19% |
| Go | 1.7826 | 1.7916 | 1.7819 | 0.0514 | 0.0311 | 95.56% | 96.33% |
| Python | 2.0292 | 2.0395 | 2.0370 | 0.0887 | 0.0513 | 93.02% | 94.63% |
| All | 2.5148 | 2.5381 | 2.5184 | 0.0797 | 0.0454 | 92.47% | 94.22% |

Over all rows the median KLD is 0.0055 for IQ3_S and 0.0031 for W4G32, and the 99th percentile 1.12 and 0.67. The paired
difference, W4G32 minus IQ3_S, is −0.0343 (95% interval −0.0385 to −0.0301, 10,000 resamples of whole windows), and its
interval is below zero in every corpus. The int4 experts lose 43% less than the IQ3_S ones.

Both numbers hold everything the packs share: the int8 dense projections and head, the Q8_0 n-gram table and embedding,
the FP8 hyper-connections, and int8 activations and KV. The windows are texts of the system the packs run on, not a public
benchmark, and the prompts are short.

### Coarser groups in the int4 experts

The same rows with the experts' BF16 weights rounded plainly to int4 (no tuning), a scale every 32 or every 128 columns, and
with the activations' groups widened from 32 to 128 columns. The last two rows of the table come from a simulation in the
engine's kernels, not from a shipped path.

| Experts | Mean KLD | Against groups of 32 | 95% interval |
|---|---:|---:|---:|
| Plain rounding, groups of 32 | 0.0467 | | |
| Plain rounding, groups of 128 | 0.0625 | +0.0158 | +0.0137 to +0.0180 |
| The same, activations in groups of 128 | 0.0623 | +0.0156 | +0.0135 to +0.0178 |
| W4G32 pack, activations in groups of 128 | 0.0452 | −0.0002 | −0.0010 to +0.0006 |

The last row is against the W4G32 pack itself (0.0454). Weight groups of 128 lose a third more than groups of 32; activation
groups of 128 cost nothing measurable against BF16. AutoRound's groups of 32 lose 0.0013 less than plain rounding (95%
interval 0.0000 to 0.0025).

### The engine's own roundings

The prompt path rounds where a decode window does not: the BF16 matrices' products take FP16 rows; the attention's
scores take the queries as int8 codes, a scale every 64 values of a head; the int4 experts take their weights as int8
codes and their activations under one scale a row, so that a sum over all the columns is one exact integer, and leave
their outputs as int8 codes, an fp16 scale every 16 columns. A window's shared expert reads the routed experts' int8
rows. The W4G32 pack over the rows above, each line with the changes before it, against the engine without them (mean KLD 0.0445):

| Rounding | Mean KLD | Difference | 95% interval |
|---|---:|---:|---:|
| BF16 matrices as FP16 rows | 0.0447 | +0.0002 | −0.0006 to +0.0009 |
| Attention scores on int8 queries | 0.0448 | +0.0004 | −0.0004 to +0.0012 |
| Experts' int8 rows, one scale each | 0.0452 | +0.0007 | −0.0001 to +0.0015 |
| Experts' int8 outputs; the shared expert on the experts' rows | 0.0452 | +0.0007 | −0.0001 to +0.0014 |

These are runs on two cards. The order of the sums moves the loss as much: the engine without the roundings loses
0.0007 more on one card than on two, and 0.0025 more on the Python rows alone. There, each window's mean of a run on one
card and one on two puts all the roundings together at +0.0006 (95% interval −0.0003 to +0.0015).

Where a read is cut moves the reply too: what is left of eight rows or fewer goes through a decode window's kernels. A
conversation that goes on from a checkpoint is cut there, and leaves the bits of the same read, cut at the same place,
from token 0. Over the rows above, a cut 2, 8, 32 or 65 tokens before the prompt's end changes the likeliest token of 3.5%
to 3.6% of the rows and loses 0.0007, 0.0000, 0.0001 and 0.0003 less than one read. The four together lose 0.0003 less
(95% interval 0.0007 less to 0.0002 more), so neither path's kernels are the worse ones.

`qwen4exp_f16_gemm_parity`, `qwen4exp_qsa_parity` and `qwen4exp_w4_experts_parity` compare the products with a CPU
reference in double precision, and `qwen4exp_basinkv_parity` the attention through the offloaded cache bit for bit with the resident one.

## Exact sparse selection

At 270 W per RTX 3090, the tiled selection for four queries at 480,628 cells took 23.5 µs,
against 207.1 µs for the full-row selection. The two kernels and the CPU stable sort returned
identical cell ids on 274 mixed rows up to 524,288 cells, including signed zero, infinities,
NaNs, incomplete tails and ties too large for the candidate buffer. Compute Sanitizer reported
no errors in memcheck, initcheck, synccheck or racecheck.

In a two-card ABBA replay of a 480,000-token input with the same sampling seed, all eight
384-token outputs matched. Cold input throughput went from 6,637 to 7,419 tokens/s and decode
from 173 to 207 tokens/s (11.59 to 9.61 ms per window). This is a single long conversation
fixture. The comparison isolates the selection change.

## Combined engine changes

A second ABBA run compared the initial GSQ-RCO implementation (`c868075f`) with the
optimized engine (`a5b28faf`). Both used the same IQ3_S pack, all experts resident,
int8 KV and DFlash 2 with a window of eight on two RTX 3090 cards at 270 W each.
The 480,000-token input was read cold once per process. Each process generated
384 tokens twice, with temperature 1, top-p 0.95, top-k 20 and seed 42. The table
gives the mean of the two processes per build.

| Measurement | Initial | Optimized |
|---|---:|---:|
| Cold prompt (tokens/s) | 6,600 | 7,828 |
| Decode (tokens/s) | 172.6 | 253.9 |
| Time per verification window (ms) | 11.65 | 7.85 |

All eight sequences matched. Greedy generation also matched on three fixtures of 512
tokens each. With drafting disabled, every recorded log probability and top-1 token
matched the initial engine at the 154,876 positions above. This checks the target
path. The draft shortlist can change proposals and acceptance on other inputs.

## Q8_0 table placement

With 524,288 tokens of capacity, the two RTX 3090 cards at 270 W each held 8.50 GiB of Q8_0 rows
apiece. That left 3.27 GiB of the table in pinned host memory. On the same cold 480,000-token input
the engine's resident memory after generation fell from 21.55 to 4.55 GiB. Peak resident memory during
loading fell from 25.82 to 8.83 GiB. These figures exclude the Python server. Total device usage,
including other processes, peaked at 20.87 and 21.46 GiB. The 384 generated token IDs matched at
seed 42. Free VRAM at load time determines the actual split.

A separate ABBA run of `granite-bench` on the same pair at 270 W per card used seed 42,
int8 KV and DFlash 2 with a window of eight. All experts stayed on the cards. Each column is
the mean of two fresh processes.

| Fixture | Host table (ms/window) | Split table (ms/window) | Host (passes/s) | Split (passes/s) |
|---|---:|---:|---:|---:|
| Conversation | 7.016 | 7.034 | 142.53 | 142.16 |
| Structured output | 8.603 | 8.608 | 116.24 | 116.18 |
| Prose | 6.460 | 6.455 | 154.81 | 154.91 |

The 16k prefill fixture averaged 8,911 and 8,900 tokens/s respectively. Proposal counts varied.
All 1,536 greedy token IDs matched across the three fixtures. The gather test compares one- and
eight-token windows, both card boundaries, out-of-range hashes and a table fully resident on the cards
against the mapped file, bit for bit.
