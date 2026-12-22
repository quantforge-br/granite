# Inkling 2 Mini drafting

How [Inkling 2 Mini](inkling2.md#drafting) drafts tokens and which drafters load.

## DSpark

On when the model file has the DSpark drafter or `--drafter FILE` gives one. One block pass drafts up to seven tokens: three dense layers over the anchor and seven
mask rows, reading keys and values made from the target's visits 5, 23 and 41 and its final state, then a recurrent Markov
head over the target's head (screened through 2-bit copies of its rows). The draft policy picks each window by expected
tokens per millisecond (`include/granite/spec/draft_policy.hpp`). `--spec N` caps the window (default 8: the last accepted token
plus the block); `--spec 1` turns it off. The target checks every draft: output is plain decoding's.
A window also takes a draft copied from an earlier repeat of at least 3 tokens of the context when the policy expects more
from it than from the block: upstream, a 2,405-token copy prompt decoded 13 % faster.

`--drafter FILE` takes the drafter from another file: a `.granite` pack that carries one, or Unsloth's DSpark GGUF of the
model (architecture `dflash`: `dspark/dspark-Inkling-2-Mini-BF16.gguf`, or `dspark-Inkling-2-Mini-Q8_0_Old.gguf` with
Q8_0 projections). Their names map onto the pack's and the Markov head's 966 padding token rows are cut; both load to the
pack's drafter bytes (`inkling2_drafter_parity`). With the UD-Q4_K_XL GGUF on one RTX 3090 at 270 W, the BF16 file and the
pack's drafter both decode conv 167, struct 317 and prose 139 tok/s. llama.cpp's later DSpark layout (Unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf`: its own output rows, `markov_w2`, and per-layer context mixes) is refused.

## DFlash 2

The DFlash 2 drafter of the model ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) is a
file of its own, converted once and given with `--drafter`, for the pack and for a GGUF, on one card or two. It takes the
place of the pack's DSpark drafter:

```sh
python3 -I tools/convert/inkling2_dflash2.py Inkling-2-Mini-DFlash2 Inkling-2-Mini-DFlash2-BF16.granite
bin/granite --serve --model model.granite --drafter Inkling-2-Mini-DFlash2-BF16.granite --gpu 1,0 --kv int8
```

`inkling2_dflash2.py` reads the checkpoint's `config.json` and `model.safetensors` and writes a `dflash2` section: the
matrices and the selector's tables BF16 as stored, the norms and the convolutions' base kernels F32, and the geometry the
engine checks against the model. The embedding, its norm and the output head are the target's.

- Five layers over the anchor and seven mask rows, reading keys and values made from the same four target states as DSpark's.
  Every layer looks back 2,048 positions and every row of the block sees the whole block. Each layer's attention and MLP sit
  between two-tap convolutions over the block's rows, whose kernel is a stored one plus one the rows project themselves.
- The head's 16 likeliest tokens of each row come from its 2-bit copy (the 64 best rescored exactly). The selector then walks
  the rows, adding to each candidate a score from the token before it, and the policy sizes the window from the walk's
  chances over the 16.
- The block's products and the selector's projection round to NVFP4 as the file loads, the context's projections to Q8_0.
  The drafter takes 0.74 GiB, all on the first card. Over 216 greedy blocks the target keeps 2.17 drafts a block of seven,
  2.22 with the checkpoint's own values.
- `--diag-dump` writes the first 24 blocks to `dflash2.bin`; `tools/inkling2_dflash2_ref.py` replays them from the
  checkpoint in numpy, with the engine's roundings under `--as-engine`.

## Which one

DFlash 2 decodes a short context faster; with tens of thousands of tokens in context DSpark is the faster one for
conversation and structured text. DFlash 2 looks back 2,048 positions, DSpark's last layer reads the whole context.
GSQ-RCO IQ3_S on two RTX 3090s at 270 W, `--kv int8`, tok/s with the drafts accepted and the drafts a window:

| Context | Fixture | DSpark | DFlash 2 |
| --- | --- | ---: | ---: |
| Short | Conversation, 6 seeds | 289 (53 %, 2.2) | 302 (53 %, 2.8) |
| | Structured, 10 prompts | 532 (84 %, 4.7) | 545 (85 %, 5.2) |
| | Prose, 6 seeds | 243 (42 %, 1.6) | 277 (47 %, 2.4) |
| 30,000 tokens | Conversation, 2 seeds | 312 (62 %, 2.9) | 271 (54 %, 2.8) |
| | Structured | 563 (90 %, 5.9) | 535 (88 %, 5.8) |
| | Prose, 2 seeds | 250 (51 %, 2.0) | 252 (50 %, 2.4) |
| 100,000 tokens | Conversation, 2 seeds | 284 (65 %, 3.1) | 231 (50 %, 2.7) |
| | Structured | 428 (82 %, 5.2) | 390 (76 %, 4.8) |
| | Prose, 2 seeds | 212 (48 %, 2.1) | 226 (48 %, 2.7) |

The long contexts hold this repository's documentation, asked about in the last line. Conversation and prose sample at
temperature 0.6; the structured texts are greedy, so both drafters write the same one.
