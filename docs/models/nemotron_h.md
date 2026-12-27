# Nemotron Cascade 3 30B A3B

Granite's `nemotron_h` path runs NVIDIA's Nemotron Cascade 3 30B A3B, a hybrid of Mamba-2, attention and mixture-of-experts
layers, in tensor parallel over two sm_86 cards. Build it with `-DGRANITE_MODELS=nemotron_h`, `maintained` or `all`
([building](../building.md#models-in-the-build)). The supported pack keeps 5-bit experts and a BF16 Mamba. What granite
supports: [models](index.md). Rounding and validation: [precision](../precision/nemotron_h.md).

## Pack

One `.granite` file, converted from three sources: the release's directory (its configuration, tokenizer and chat template; no
weights are read from it), a GGUF with the 5-bit experts, and a BF16 GGUF with everything else.

```sh
python3 tools/convert/convert.py --checkpoint RELEASE_DIR --trunk BF16.gguf --gguf LayerFit-Q4_K_XL.gguf \
  --sums SHA256SUMS --name "Nemotron Cascade 3 30B A3B Q5" --out model.granite
python3 tools/model_file.py verify model.granite
```

| Tensors | Format |
| --- | --- |
| Routed experts, up projections | Q5_0, the GGUF's blocks bit for bit |
| Routed experts, down projections | Q5_1 or Q5_0 as the GGUF has them, bit for bit |
| Shared expert, attention, output head | Q8_0, rounded once from BF16 as ggml rounds |
| Mamba-2 projections, token embedding | BF16 |
| Norms, router, convolutions, the recurrence's vectors | FP32 |

`--sums` names a list by `sha256sum`: a source file that does not match its line stops the conversion. A GGUF whose experts are
Q5_0 in both roles converts too. The file holds each projection as the two cards' shares, in the order the kernels read
(`tools/convert/units32.py`), so a start copies them as they are. Mamba's projections alone change on the card: a start makes
[11-bit values](../precision/nemotron_h.md#arithmetic) of them, which take 31% less memory and are read that much faster.

## Architecture

Width 2,688, vocabulary 131,072, no position encoding. 52 layers, each one block behind an RMS norm: 23 Mamba-2 (64 heads of
64 channels, 128 states, eight groups, a four-tap convolution), 6 attention (32 query heads over two key and value heads) and
23 MoE (128 routed experts of 1,856, top 6, and a shared expert of 3,712; `relu(x)²`). A token costs 3 KB of keys and values on
each card, in FP16; Mamba's states have a fixed size.

## Running the pack

```sh
bin/granite serve --model model.granite --drafter drafter.granite --gpu 0,1 --max-context 262144
```

The path takes exactly two alike cards with peer access and one session. There is no `--kv` choice.

A window's kernels replay from captured graphs, on each card four for a shape of window: a shape's first window runs from the
stream, its second is captured. A card starts a graph when all of it has been submitted, so the first ones are short: the card
works on them while the rest is on its way.

## Two cards

Both cards read, normalize and route the same residual rows. Each holds half of every product: four of Mamba's eight groups, 16 query
heads with one key and value head, half of the hidden rows of every expert, and half of the vocabulary in the head. The cards
exchange their parts of a block's output, rounded to FP16, and add them in one order, so both hold the same bits.

- A window (up to 16 rows) exchanges inside its kernels, through words in the other card's memory.
- A prompt runs up to 4,096 rows at a time, in two waves when it has more than 768: a card computes one wave while the
  other wave's parts cross the link.

## Conversations

A window whose rows may be dropped (wrong drafts) leaves Mamba's states where the window starts and keeps its rows in a ring;
the next run takes the kept ones first. Going back inside the last window is therefore a change of position. Anything further
back starts at a checkpoint: the states, the convolutions' last rows and, with a drafter, its context. A conversation stored
by a start with other options has another size and is read again from its text.

## Drafting

The pack carries no drafter. A DFlash 2 drafter is a file of its own, converted once and given with `--drafter`:

```sh
python3 tools/convert/nemotron_h_dflash2.py Nemotron-Labs-Cascade-3-30B-A3B-DFlash2 drafter.granite
```

The converter reads both published ones, [latencylabs'](https://huggingface.co/latencylabs/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2)
and [leventct's](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2). Its projections are rounded once from
BF16 to Q8_0; the selector, the convolutions' kernels and the norms keep the checkpoint's values.

- `--drafter FILE` alone verifies windows of at most 8 rows, the drafter's block: the last pick and seven drafts. `--spec N`
  lowers the cap; `--spec 0` turns the drafter off, and `--spec` above 1 without the file is refused.
- Both are five layers that read keys and values made from the model's residual after five or six of its blocks, kept per
  layer in a ring. leventct's reads the last 2,048 positions and is causal; latencylabs' reads 4,096 in four layers and 8,192 in the
  fifth, and a row reads the whole block.
- The two cards share the drafter's layers as they share the model's. The block's rows go through the model's head, and a selector
  walks one token a row through each row's 16 likeliest.
- The model verifies the drafts in its next window, so a greedy reply is the reply `--spec 0` gives. A sampled request
  without a seed has its drafts drawn at the request's temperature, and a window keeps each by speculative sampling.

## Chat, thinking and tools

The server renders the release's chat template and reads the reply by the ids of its control tokens: reasoning up to
`</think>`, the answer, and calls as `<tool_call><function=NAME><parameter=P>` blocks. Thinking is on by default. The model has no
levels of effort: `none`, or `enable_thinking: false`, turns it off, and every other level leaves it on. The pack's sampling defaults
are the model card's, temperature 1 and top-p 0.95.

## Memory and speed

The most memory each card held while a server with leventct's drafter read a prompt of nearly the whole context and answered from it:

| `--max-context` | Prompt (tokens) | GPU 0, GPU 1 (MiB) | Whole request (s) |
| ---: | ---: | ---: | ---: |
| 262,144 | 218,933 | 14,211, 14,021 | 27 |
| 524,288 | 474,261 | 14,979, 14,789 | 95 |
| 1,048,576 | 959,582 | 16,515, 16,325 | 330 |

A layer of attention compares each position with every one before it, so the longest prompts read more slowly.

`granite-bench` on two RTX 3090s at 270 W each, seed 7, three repetitions:

| | No drafter | latencylabs | leventct |
| --- | ---: | ---: | ---: |
| 512-token prompt (tok/s) | 11,955 | | |
| 2k prompt (tok/s) | 14,945 | 14,050 | 14,628 |
| 16k prompt (tok/s) | 15,126 | 14,767 | 15,086 |
| 64k prompt (tok/s) | 12,364 | | |
| 128k prompt (tok/s) | 9,832 | | |
| Decode: conversation, structured, prose (tok/s) | 297, 299, 297 | 345, 801, 298 | 386, 819, 317 |
| Window: conversation, structured, prose (ms) | 3.37 | 5.34, 6.84, 5.11 | 5.26, 6.85, 5.05 |
| Tokens a window: conversation, structured, prose | 1 | 1.84, 5.48, 1.52 | 2.03, 5.61, 1.60 |

leventct's drafter is ahead in all three texts. Both cards stay at their power limit through a long prompt, so its kernels run at
about 1.3 GHz instead of 1.9.

## Limits

- Text only; one session; no idle sleep and no lent VRAM.
- No 4-bit or FP8 packs, and no other size of the model: the kernels are compiled for this one.
