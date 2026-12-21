# NemoChonk Nano 95B A7B

Granite's `mistral5` path runs the NemoChonk Nano 95B A7B hybrid Mistral 5 pack in tensor parallel over two sm_86 cards. The supported local pack keeps routed experts in IQ3_XXS and the trunk in MXFP6.

## Running the pack

Use one session, two peer cards and an explicit KV format.

```sh
bin/granite --serve \
  --model /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  --gpu 1,0 --expert-mode tp --kv fp8 --spec 0 --max-context 262144
```

`--expert-mode peer` keeps whole experts on cards. `tp` splits each expert across the pair. The Mistral 5 path requires two cards and one session; `--spec 0` is the default without a [drafter](#drafting).

## Drafting

The pack carries no drafter. The release's DFlash 2 drafter is a file of its own, converted once and given with
`--drafter`:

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
- The drafter is five layers over a block of 16 rows: the model's last pick and 15 mask rows. They read keys and values
  made from the model's residual after mixers 0, 10, 19, 29 and 39, kept per layer in a ring: the last 4,096 positions
  for four layers and the last 16,384 for the fifth, whose heads are not rotated.
- Each layer wraps its attention and its MLP in a four-tap convolution over the block's rows, whose kernel is the
  layer's base kernel plus one the rows project themselves.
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

### Two cards

The layers run on the first card. A layer's MLP is two halves of its hidden rows, a card each: the second card reads
the MLP's input from the first and sends back its part of the output. The head is the model's, half of the vocabulary on
each card; the first card ranks and merges the rows' candidates. The selector's tables and its walk are the second
card's. That split leaves both cards room for 262,144 positions with an fp8 cache: 22.9 and 23.2 GiB at the peak against
22.4 and 22.5 GiB without the drafter.

A window of drafts may be dropped from its first wrong draft. The session holds the recurrent state before such a
window and keeps each DeltaProduct layer's prepared rows, so the rows it keeps are scanned again from the held state
instead of run through the model.

### Measured

Two RTX 3090 at 270 W, IQ3_XXS experts, MXFP6 trunk and drafter, fp8 cache, `--spec 8` against `--spec 0`, runs in ABBA
order, greedy or seeded so both sides write the same tokens.

| | `--spec 0` | `--spec 8` | drafts kept |
| --- | --- | --- | --- |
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

### Limits

- A thinking budget caps the pass itself, so the reply goes on from the rows the session holds. A reply cut any other
  way before the end of the last window (a stop string, a client that leaves, a budget on a request whose output cap
  the engine fits to the context) is read again from the prompt's checkpoint: a conversation resumes at a checkpoint
  or where the session stands, which is the window's end. The rows read that way differ from decode rows in their last
  bits, so the text after such a cut can differ from `--spec 0`.
- No draft trees: the DeltaProduct layers hold one recurrent state, which a window's rows follow in order.

## Residual refusal edit

The optional `--edit` flag loads an OpenUncensored safetensors residual edit. It does not rewrite the `.granite` file or the IQ3_XXS expert bytes. The edit is applied after each block's dense residual writer and is copied to both cards. `--edit-strength` accepts one value or three comma-separated values for the rank-3 basis.

```sh
bin/granite --serve \
  --model /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  --edit /models/OpenUncensored/abliteration_edit.safetensors \
  --edit-strength 1.0 \
  --gpu 1,0 --expert-mode tp --kv fp8 --spec 0 --max-context 262144
```

The edit loader accepts the rank-3, width-3072, block-8-to-35 file format. It verifies finite values and orthonormal bases before allocating the edit. Strength zero leaves all edit pointers disabled, which is the force-zero control. Strength values are limited to `[0, 2]`.

The projection's sums run in a fixed order, so a row holds the same bits in every run and in a window of any width: greedy replies repeat, and the drafter keeps the text of `--spec 0` with the edit on (12 of 12 turns, 156.8 against 213.4 tok/s).

The external edit is intentional. It keeps the source pack reusable and makes rollback a profile or command-line change. Record the edit hash with the pack hash in the experiment provenance.

## Validation

Start with the short smoke test from the `local-abliteration` skill. Compare the base, force-zero, `0.75`, `1.0` and `1.15` variants with `--spec 0`, temperature zero and the same prompt set. Run the full quality and capability evaluation only after selecting a candidate. The current pack has no BF16 quality reference in this backend, so report paired task deltas and benign-prompt KL separately.

The repository includes a wrapper for the fixed Granite fixtures:

```sh
tools/nemochonk_edit_smoke.sh \
  /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  /models/OpenUncensored/abliteration_edit.safetensors \
  /tmp/nemochonk-edit-smoke 1,0
```

It starts a fresh process for each variant and stores JSON reports and engine logs. The wrapper uses the current binary, `--spec 0`, seed 42, the `conv`, `struct` and `prose` fixtures, and one 16k prefill. It does not promote a candidate or modify a profile.
