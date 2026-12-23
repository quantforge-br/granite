# NemoChonk Nano 95B A7B

The [supported pack](../models/mistral5.md#pack) keeps the routed experts of its 28 MoE layers in IQ3_XXS. The
migration copies them unchanged from the one GGUF it accepts, checked by its SHA-256, after every router of that file
matched the pack's byte for byte. The blocks' matrices and the head are MXFP6: E2M3 codes under a power-of-two scale
per 32 values, rounded once from the migrated pack's MXFP8, which costs about 1.2% of the weights' RMS on the Nano
Preview. The MTP layer's experts stay MXFP4 and nothing reads them. The token embedding is BF16.

Activations are FP32 rows, as are the three residual streams and the DeltaProduct state. A trunk product reads its input
rounded to BF16, to the nearest even, and an MXFP6 product's outputs hold the bits of the MXFP8 product over the same
values. The routed experts run on the tensor cores with exact weights over FP16 rows, where a value past FP16's finite
range takes the range's end. The attention's softmax is FP32.

`--kv` sets the form of the sparse layers' keys and values. `fp8`, the default, is the release's: E4M3 codes under a
power-of-two scale per 128 values. `int8` uses a scale of the largest magnitude over 127 per 128 values. The indexer's
keys are 128 E4M3 codes under a power-of-two scale, and a query is rounded per row and head to E4M3 before it scores
them. Among equal scores the lower position is selected.

On two cards each card computes its part of a row and the two parts are added, each rounded to FP16, on both cards
before the next read, so both hold the same bits of the streams.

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

| `--kv fp8` | Rows | IQ3_XXS experts: KL | Same top-1 | MXFP4 experts: KL | Same top-1 |
|---|---:|---:|---:|---:|---:|
| All | 491,059 | 0.0466 [0.0436, 0.0496] | 92.95% | 0.0066 [0.0063, 0.0070] | 97.19% |
| Chat | 278,295 | 0.0550 | 91.79% | 0.0075 | 96.80% |
| Code | 115,312 | 0.0280 | 95.23% | 0.0046 | 97.89% |
| Reasoning | 10,297 | 0.0086 | 98.08% | 0.0021 | 98.78% |
| Several languages | 65,485 | 0.0557 | 92.52% | 0.0072 | 97.22% |
| Tools | 9,140 | 0.0222 | 95.54% | 0.0046 | 97.92% |
| Long context | 12,530 | 0.0321 | 93.97% | 0.0077 | 97.21% |

The first pack is the supported one. The second has the release's own experts under the same trunk: they take
6.2 GiB more on each card, which two 24 GiB cards do not have, so that pack only shows where the loss comes from: the
experts' format, for 86% of it.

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
- the DeltaProduct convolution, preparation and scan, one call against row by row, bitwise;
- the cache rows in FP8 and int8 and the attention over them, the indexer's scores and its top-k;
- the MXFP8, MXFP6 and BF16 products: a column alone against the same column among others, a row range against the
  whole matrix, and MXFP6 rows against MXFP8 rows of the same values, all bitwise;
- the routed experts against the host's dequantized IQ3_XXS rows, and an entry alone against the same entry in its
  group, bitwise.

Greedy text across the paths, over 12 turns:

| Compared | Same text |
|---|---:|
| `--spec 0` against the drafter | 12 of 12 |
| the same pair with `--edit` at strength 0.75 | 12 of 12 |
| two `--spec 0` runs with `--edit` | 12 of 12 |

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
  /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  /models/OpenUncensored/abliteration_edit.safetensors \
  /tmp/nemochonk-edit-smoke 1,0
```

It starts a fresh process for each variant with the current binary, `--spec 0`, seed 42, the `conv`, `struct` and
`prose` fixtures and one 16k prefill, and stores JSON reports and engine logs. It does not promote a candidate or
modify a profile.
