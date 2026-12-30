# Adding a model

A model lives in `src/models/<arch>/` and `include/granite/models/<arch>/`. Shared code never names it;
`tools/check_model_layering.sh` checks that shared code includes no model header, links no model library and holds no
model's name or width, and that a model includes no shared kernel beyond the [shared layer](#kernels).

## What a model writes

- An adapter (`include/granite/model/adapter.hpp`): validate the file, describe it, make its `LoadedModel`, name its tokens,
  pre-tokenizer and tool-call form. It is `granite::models::<arch>::make_adapter()`, in the library `model_<arch>`.
- A `ModelSession` with `decode_window`, `prefill_chunk` and the state calls it supports.
  A model whose conversations resume from checkpoints lists its running state in `running_state` (device regions, in a fixed
  order, and a host head) and takes the head back in `running_restored`; the shared engine copies it through page-locked blocks
  (`core/checkpoint_transfer.hpp`) and never reads the model's memory itself.
- A dialect in `serve/models/`: prompt rendering, output parsing, stop texts. `dialect_for` (`serve/models/__init__.py`)
  maps the architecture id to it.

Registering it is one word: the id in `GRANITE_BUILTIN_MODELS` (`cmake/models.cmake`), which adds it to `-DGRANITE_MODELS`
([building](building.md#models-in-the-build)) and to the registration in `src/models/builtin.cpp`; a model in the maintenance
scope also joins `GRANITE_MAINTAINED_MODELS`, which the default `maintained` build uses. Everything of the model in
the build (its libraries, kernels, tests and tools, in `CMakeLists.txt` or in its own `src/models/<arch>/<arch>.cmake`) sits
under `if(GRANITE_MODEL_<ARCH>)`, so a build without it compiles none of it.

The router then needs one config entry. Nothing in the server outside `serve/models/` names a model.

## Fixtures, flags and loading

- Benchmark token ids go in `data/bench/<arch>`. `--quality` needs a BF16 reference.
- A [community row](community.md) needs the adapter's `model_name`, listed in `tools/check_benchmarks.py`, and the session's
  `info_words` with `kv=` and `program::spill_words`.
- Flags: `parse_flag` and `finish_flags`. A flag a model lacks is the normal unknown-argument error. Token id flags default to the pack's tokens.
- The start (`ModelAdapter::start`) runs in three steps. The model's `plan` decides and allocates everything, in the order its
  sizing depends on (weights, then what is sized from the memory left: caches, the RAM tier), and queues every
  range of the file it reads in one `LoadPlan` (`granite/core/loader.hpp`), with copies of bytes the plan itself places (a second
  home) as memory sources; nothing is placed yet. The start announces the plan's bytes as the one total, places
  them in one unbuffered pass on a thread pool (the ranges bound for a card first, the main card then the others, each streamed
  through small pinned staging; then the ranges bound for RAM; `granite load: stages <target>...` lists the destinations in
  order and `granite load: into <target>` names the stage the pass is in; `granite load: weights <done> <total>` is the one
  progress count, and `granite load: share <target> <done> <total>` gives each destination's part), then calls the model's
  `attach`: what needs the bytes landed (packed forms,
  checks) and the sessions, when nothing was sized after them. A model makes its sessions in
  `plan` instead when a cache or tier sizes itself from the memory they leave. `core/ram_load` allocates and pins the RAM tier:
  `plan` allocates it, the pass gives it its pages as it reads into it, and it is pinned once its reads have landed (in
  `attach`, or as a step of the plan, `LoadPlan::after_reads`, when the pass copies from it), so a start holds no RAM before
  its bytes arrive; a tier sized before that pin leaves the VRAM the pin maps on its card free (`pin_mapping_bytes`).
- Conversations: `save_cells` and `restore_cells` give the RAM and disk tiers what they need.
- `--batch N` slots (the server's `--parallel N`) in one pass through the weights: derive the session from
  `model::BatchSession`, write its hooks and run
  the batch check, see [batched decoding](design/batching.md#adding-batching-to-a-model).

## Kernels

A new model follows Muse Glimmer (`src/models/muse_glimmer/kernels/`): its hot kernels are its own.

- Every product, MoE, attention, recurrence and fusion with the link or the residual is a `.cu` in
  `src/models/<arch>/kernels/`, declared in `include/granite/models/<arch>/kernels.hpp`, with the model's dimensions as
  `constexpr` and only its pack's weight formats.
- Nothing of the model goes into `src/kernels/cuda/` or `src/prefill/`: no weight format and no fast path for its
  widths.
- From the shared folders the model includes the infrastructure (`pair_sum`, `sampler`, `logprobs`, `elementwise`,
  `row_norm`, `gqa_attn`, `dense_ops`, `router`) and the header-only device primitives. `SHARED_KERNEL_HEADERS` in
  `tools/check_model_layering.py` is the list, and the check fails on any other header of those folders.
- The model's libraries link `kernels_infra`. `kernels_legacy_gguf` (the GGUF-format kernels) is built only for the
  models that still run on it and takes no new one.
- A step two models need is a `__device__` function in a `.cuh` under `include/granite/kernels/`, with no `__global__`
  kernel in it, which each model's kernel inlines.
- One `.cu` per heavy variant, each about a minute or two alone ([contributing](../CONTRIBUTING.md#code-structure)).
- Every new kernel gets a parity test and a microbench line.
