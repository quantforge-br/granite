# Qwen4-35B-A3B

Qwen's Qwen4-35B-A3B (architecture id `qwen4exp`), built with `-DGRANITE_MODELS=qwen4exp` or `all`
([building](../building.md#models-in-the-build)). It is experimental: one card or two in tensor parallel, no drafter
yet, the prompt read in windows of 8 rows. What granite supports: [models](index.md).

## Pack

One file, `Qwen4-35B-A3B-NVFP4.granite` (34.4 GB), Basalt's `Qwen4-35B-A3B-NVFP4.basalt` from
[jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) with its container renamed:
`tools/migrations/pack_to_granite.py OLD.basalt NEW.granite` copies every section byte for byte. Its sections:

| Section | GiB | Form |
| --- | ---: | --- |
| `experts` | 16.9 | routed experts, NVFP4 or Q4_0 (all three projections one format), 256 a layer |
| `gguf` | 11.2 | the n-gram table (IQ4_NL, 160 M rows) and the Q8_0 token embedding |
| `dense_i8` | 1.3 | attention, delta-net, shared-expert and indexer projections, int8 rows with FP32 row scales |
| `head_i8` | 0.5 | output head, int8 rows |
| `hc_fp8` | 0.3 | hyper-connection low-rank matrices, E4M3 with BF16 row scales |
| `dense` | 0.1 | norms, gates, router and small matrices, BF16 and F32 |
| `dflash2`, `mtp/*` | 0.8 | the DFlash 2 and MTP drafters (not run yet) |
| `vision/*` | 0.9 | vision encoder (not run) |

`tools/convert/gptq_pack.py --pack IN.granite --checkpoint DIR --out OUT.granite` writes the pack again with the routed
experts and the output head of a GPTQ checkpoint (int4, symmetric, group 32, no act-order): the experts as Q4_0, each
group's codes and fp16 scale moved into a block unchanged, at NVFP4's size; the head as `head_i4` (0.27 GiB) in place of
`head_i8`, the same codes and scales with its rows in blocks of 32. Both are the checkpoint's values exactly. Every other
section is copied byte for byte.

## Architecture

40 layers: 30 Gated DeltaNet layers and 10 sparse-attention (QSA) layers, each QSA layer's lightning indexer picking the
blocks of the int8 cache a query reads. Four hyper-connection streams carry the residual; a layer reads them through a
low-rank mix and writes back with a gate. Every layer adds a per-layer n-gram embedding: sixteen rows of the table,
hashed from the token and its two predecessors. 256 routed experts, top 8, and a gated shared expert; vocabulary 248,320.

## Memory

The weights take 19.4 GiB of the card. The n-gram table stays in RAM (10.7 GiB, page-locked), read by the card through its
mapping, 16 rows a token a layer. `--max-context` defaults to 8,192. With the int4 head an RTX 3090 that drives no display
holds the full 262,144 the model takes, and one that drives a desktop 253,952. With `head_i8` (0.2 GiB more) the full
context needs 70 MiB more than an RTX 3090 leaves.

`--kv` takes `int8` only, the form the attention kernels read.

## Two cards

`--gpu 0,1` on two alike cards with peer-to-peer access runs the model tensor parallel. Each card holds half the heads of
every Gated DeltaNet layer, one key/value head of every sparse-attention layer with the query heads that read it (and that
head's cache), half the rows of every expert and of the shared expert, and half the vocabulary of the head; the indexer,
the hyper-connections, the router and the embeddings run whole on both, so both cards select the same cells. After every
layer's mixer and after every FFN each card sends its part of the block's output to the other, and the next
hyper-connection read adds the two parts, so both cards hold the same bits of the residual streams. Each card scores its
half of the vocabulary; the second card's logits are copied to the first, which draws. The weights take 10.2 GiB of each
card and the full 262,144 context fits.

## Chat, thinking and tools

The prompt is Qwen4's own encoder, not a Jinja template: compact thinking (`<think>...</think>` with no blank lines), the
effort in the system turn, tool results in a `tool` turn. Thinking is on by default; `enable_thinking: false`,
`chat_template_kwargs.thinking: false` or an effort of `none` turns it off.

| Client effort | The encoder's level |
| --- | --- |
| `none` | thinking off |
| `minimal`, `low` | `low` |
| `medium`, `high` | `high` |
| `xhigh`, `max` | `xhigh` |

Tool calls are `<tool_call><function=NAME><parameter=KEY>...` blocks, Qwen3.5's form; only the control token opens one, so
markup quoted in a message stays text.

## Limits

- The drafters, prompt skip, conversation checkpoints and images are not built.
- The prompt runs through the decode kernels, 8 rows a window.

## Speed

RTX 3090s at 270 W, the pack `gptq_pack.py` writes (Q4_0 experts, int4 head), `--kv int8`, no drafter, 512 tokens after
a short prompt: 167 tok/s decode on one card (6.0 ms a token) and 223 tok/s on two (4.5 ms). A 4k prompt reads at about
700 tok/s on one card and 930 on two.
