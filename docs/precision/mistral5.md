# NemoChonk Nano 95B A7B

The [supported pack](../models/mistral5.md#pack) keeps the routed experts of its 28 MoE layers in the formats of
ISTA-DASLab's GSQ-RCO IQ3_S build: a layer's up projections in IQ3_S, IQ3_XXS or IQ2_XXS and its down ones in IQ3_S,
IQ3_XXS or IQ2_S. The migration copies them unchanged from the one GGUF it accepts, checked by its SHA-256, after every router of
that file matched the pack's values exactly. The blocks' matrices and the head are MXFP6: E2M3 codes under a power-of-two scale
per 32 values, rounded once from the migrated pack's MXFP8, which costs about 1.2% of the weights' RMS on the Nano
Preview. The MTP layer's experts stay MXFP4 and nothing reads them. The token embedding is BF16.

Activations are FP32 rows, as are the three residual streams and the DeltaProduct state. MXFP6 products and the routed
experts read their input as int8, 128 values under one scale: the largest magnitude over 127, kept to 16 significant
bits. Their weights are exact int8 operands: a block of 128 MXFP6 values under the largest of its four scales, an IQ
block's signed magnitudes. A block's product is then an exact int32 sum, and an output adds its row's blocks in FP32 in
a fixed order. The pack's BF16 router and latent projections become int8 at load, rounded as activations are, and read
int8. Over 200,006 rows of 166 conversations that moved the KL against the release by +0.0001 [−0.0001, +0.0003] from the
BF16 products, and the same top-1 by −0.08 points [−0.14, −0.01]. The DeltaProduct's decay and step inputs and the
indexer's keys are BF16 on both sides, in blocks of 64 values added the same way; an MXFP8 matrix also reads BF16. The
attention's softmax is FP32.

A prompt's rows take two shorter ways. The DeltaProduct runs them in blocks of 16: its vectors and a copy of the state
are BF16 in the products, and the FP32 state is updated once a block. The sparse attention reads its queries and keys as
BF16 and rounds each probability to BF16 before it weighs the values. Over 61,365 rows whose context came through these
kernels, the KL against the release moved by +0.0001 [−0.0002, +0.0004] from the FP32 forms; over the long-context ones by
+0.0016 [+0.0003, +0.0029].

`--kv` sets the form of the sparse layers' keys and values. `fp8`, the default, is the release's: E4M3 codes under a
power-of-two scale per 128 values. `int8` uses a scale of the largest magnitude over 127 per 128 values. `basinkv` keeps the
same `fp8` rows, with the resident prefix on the cards and the rest in pinned host RAM; `mistral5_basinkv_parity` checks that
the paged and resident rows give the same attention bits across prompt chunks, decode windows, rewrites and eviction. The indexer's
keys are 128 E4M3 codes under a power-of-two scale, and a query is rounded per row and head to E4M3 before it scores
them. Among equal scores the lower position is selected.

On two cards each card computes its part of a row, and the kernel that reads the row adds the two parts, each rounded to
FP16: in a window on both cards, so both hold the same bits of the streams, and for a prompt's row on the one card that
keeps its streams. The bits are the same either way.

A row's result does not depend on how many rows share its call or where it sits among them, and each row reduces in
its own fixed order. A reply cut before the end of its last window is read again from a checkpoint as a prompt, and
those rows differ from decode rows in their last bits ([limits](../models/mistral5.md#limits)).

## Against the release

The release holds no BF16 experts: they were trained in MXFP4. Its reference is therefore the release itself, as the
`mistral5-nano-preview` part of [basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) stores it:
the likeliest tokens and their log probabilities after every assistant token of 417 conversations, from the release in
Mistral's vLLM fork. `mistral5_quality` runs the same tokens through the decode path in windows of 16 rows. KL is
KL(release || pack) in nats, with the mass outside the stored tokens as one outcome. The intervals (95%) resample whole
conversations.

| `--kv fp8` | Rows | KL | Same top-1 |
|---|---:|---:|---:|
| All | 491,059 | 0.0377 [0.0353, 0.0401] | 93.59% |
| Chat | 278,295 | 0.0449 | 92.49% |
| Code | 115,312 | 0.0216 | 95.78% |
| Reasoning | 10,297 | 0.0078 | 97.87% |
| Several languages | 65,485 | 0.0447 | 93.24% |
| Tools | 9,140 | 0.0197 | 95.59% |
| Long context | 12,530 | 0.0256 | 94.65% |

Most of the loss is the experts' format: with BF16 activations the release's own MXFP4 experts under the same trunk give
0.0066, and IQ3_XXS ones 0.0466. The MXFP4 ones take 6.2 GiB more on each card, which two 24 GiB cards do not have. The
int8 activations add 0.0007 [0.0006, 0.0008] to the BF16 ones over the same rows and pack.

```sh
cmake -B build -DBUILD_TESTING=ON && cmake --build build --target mistral5_quality
build/mistral5_quality model.granite ref_mistral5_nano_assistant.safetensors rows.tsv --gpu 0,1
python3 tools/quality_rows.py ref_mistral5_nano_assistant.safetensors rows.tsv
python3 tools/quality_rows.py ref_mistral5_nano_assistant.safetensors rows.tsv other-rows.tsv   # other minus first
```

A full run takes about ten minutes; `--conversations 0,5,9` scores some of them.

## Validation on two RTX 3090 cards at 270 W each

`granite-bench --quality` has no base for this model, since it reads a BF16 one. Each kernel is checked against a host
reference, and the text across the engine's own paths.

`mistral5_kernels_parity` compares the kernels with FP64 host references and checks that a row holds the same bits
alone, in a window and in a chunk:

- the residual streams: their write, their reads and the reads' BF16 rounding;
- the DeltaProduct convolution, preparation and scan, one call against row by row, a window's one kernel against the
  three, bitwise, and a prompt's blocks of 16 rows against the reference over 16k rows of slow decay;
- the two forms of an exchange, words inside the kernel and FP16 parts, against a sum made before it, bitwise;
- the cache rows in FP8 and int8 and the attention over them, the indexer's scores and its top-k;
- the MXFP8, MXFP6, int8 and BF16 products: a column alone against the same column among others and a row range against the
  whole matrix, bitwise, MXFP6 and int8 rows against the host's exact sums, and the int8 rounding against the host's;
- the routed experts in every format against the rows ggml dequantizes, and an entry alone against the same entry in its
  group, bitwise;
- the drafter's steps, each half of a row made on a stream of its own: against the reference, with the same bits left on both
  sides, its attention also where the rings wrap; and the picks of its screen of the head against the exact products,
  bitwise.

Text across the paths, 98 prompts of 1 to 1,027 tokens with replies of up to 200, seven of them sampled with a seed:

| Compared | Same text |
|---|---:|
| `--spec 0` against the drafter | 98 of 98 |
| the same pair with `--edit` at strength `0.75,0,0` | 98 of 98 |
| the same pair, 400 tokens after 19k, 89k and 213k tokens | 3 of 3 |

A start with `--vision dynamic` and one without it also wrote the same tokens on three chat prompts and after a
40,512-token prompt.

## Drafter

The [drafter](../models/mistral5.md#drafting) is a file of its own. Its projections are rounded to MXFP6 at a relative
RMS error of 2.8%, or to MXFP8 at 2.7%. The selector's tables, the convolutions' kernel projections, the norms and the
base kernels keep the checkpoint's values. The model verifies every draft in its next window, so the rounding moves
the number of drafts kept and never the text.

A sampled request without a seed draws its drafts from the selector's scores and keeps each by speculative sampling,
which leaves the tokens the model's distribution. A request with a seed keeps the selector's best guesses, and its
reply is the one `--spec 0` gives.

## Residual edit

The [edit](../models/mistral5.md#residual-refusal-edit) is applied after each block's dense residual writer and is
copied to both cards. Its projection adds its sums in a fixed order: `mistral5_kernels_parity` finds it within 1.41e-05
of an FP64 reference, with the same bits over 200 runs and a row alone bitwise equal to the same row in a call.

A candidate strength is judged by paired runs. Compare the base, strength zero, `0.75`,
`1.0` and `1.15` with `--spec 0`, temperature zero and the same prompts, and report paired task deltas and the KL
divergence on benign prompts separately. Run the full quality and capability evaluation only after selecting a
candidate. A wrapper runs the fixed fixtures:

```sh
tools/nemochonk_edit_smoke.sh \
  /models/NemoChonk-Nano-95B-A7B-GSQ-IQ3_S-MXFP6-Granite/model.granite \
  /models/OpenUncensored/abliteration_edit.safetensors \
  /tmp/nemochonk-edit-smoke 1,0
```

It starts a fresh process for each variant with the current binary, `--spec 0`, seed 42, the `conv`, `struct` and
`prose` fixtures and one 16k prefill, and stores JSON reports and engine logs. It does not promote a candidate or
modify a profile.
