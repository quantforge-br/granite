# GPUs

granite's kernels are built for `sm_86` (RTX 30-series Ampere) only. Two alike cards with peer-to-peer access run as one
tensor-parallel pair (`TP2`). Card requirements depend on the model:

- **`qwen4exp`** and **`inkling2`**: run on one card or two alike cards in tensor parallel.
- **`mistral5`**, **`muse_glimmer`**, **`nemotron_h`** and **`hy_v4_flash`**: require two alike cards in tensor parallel; single-card starts are refused.

One setting picks the cards: `gpu`. It means the same in the server (`--gpu`, or `"gpu"` in a model entry or the top-level
`engine` of the config), in `granite` itself and in `granite-bench`.

| Value | Cards used | Main card |
| --- | --- | --- |
| not set | GPU 0 alone; one warning at start names the other visible sm_86 cards | GPU 0 |
| `"0,1"`, `"1,0"`, ... | exactly these, in this order | the first one listed |
| `"auto"` | every visible sm_86 card; any other card is skipped with one line naming it | the one with the most memory bandwidth, then the most VRAM |

Cards are numbered as `nvidia-smi` numbers them. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list
(`CUDA_VISIBLE_DEVICES=1,0` makes `gpu 0` the card `nvidia-smi` calls 1), and its numbers are read as `nvidia-smi`'s
too. A number past the visible cards, a card listed twice, or a card that is not `sm_86` stops the start with an error.
With one card (unset, or one number) no other card is visible to the process.

## Two cards

The start prints a `gpus:` line with the cards, followed by the model's own tensor-parallel layout line. The main card
(first listed) runs the sampler and hosts the drafter, so name the card that drives no display first.

- **Tensor parallel:** both cards run every layer on the same rows (long prompts in `muse_glimmer` switch to a two-stage
  pipeline across the two cards), exchanging partial sums over PCIe P2P so both cards hold identical residual bits.
  See each model's guide for exact weight splits and memory budgets:
  [Qwen4-35B-A3B](../models/qwen4exp.md#two-cards),
  [NemoChonk Nano 95B A7B](../models/mistral5.md#two-cards),
  [Muse Glimmer 1.5 30B](../models/muse_glimmer.md#two-cards),
  [Nemotron Cascade 3 30B A3B](../models/nemotron_h.md#two-cards),
  [Hy4.1-flash](../models/hy_v4_flash.md#two-cards), and
  [Inkling 2 Mini](../models/inkling2.md#two-cards).
- **Invalid pair:** when two named cards lack bidirectional peer access or differ in SM count or shared memory per block,
  `qwen4exp`, `mistral5`, `muse_glimmer`, `nemotron_h`, and `hy_v4_flash` stop the start with an error. `inkling2` falls back to running on the first
  card alone (`CUDA1 idles (...): CUDA0 runs alone`, also triggered by `--expert-cache`).
- **More cards:** current models use at most two cards in one TP2 pair. With a third card listed, `qwen4exp` and `inkling2`
  leave it idle; `mistral5`, `muse_glimmer`, `nemotron_h` and `hy_v4_flash` stop the start (they take exactly two).
