# AGENTS.md

Granite is a local inference engine forked from Basalt. Specialize inference for the exact model, weight quantization and hardware in use. The goal is to maximize end-to-end performance while preserving correctness and model quality.

## Current support scope

Maintain these models:

- **Qwen4-35B-A3B GSQ-RCO IQ3_S** (`qwen4exp`). Both the base and Uncensored profiles use this quantization. The [hybrid pack](docs/models/qwen4exp.md#gsq-rco-iq3_s) pairs mixed IQ expert weights with a Q8_0 n-gram table.
- **Qwen4-35B-A3B AutoRound W4G32** (`qwen4exp`). The [pack](docs/models/qwen4exp.md#autoround-w4g32) is the hybrid pack with the checkpoint's int4 experts, codes and scales unchanged, in groups of 32.
- **NemoChonk Nano 95B A7B** (`mistral5`), the Mistral 5 pack with its routed experts in tensor parallel. The [pack](docs/models/mistral5.md#pack) keeps the experts of ISTA-DASLab's GSQ-RCO IQ3_S build bit for bit, a format a layer and role, over an MXFP6 trunk.
- **Muse Glimmer 1.5 30B INT4** (`muse_glimmer`). The pack keeps the release's 4-bit weights bit for bit, in groups of 256, and the engine runs the trained arithmetic: int8 activations per token (a card rounds its half of a row the cards split by that half's own largest value) and a 4-bit KV cache on the global layers.
- **Muse Glimmer 1.5 30B GSQ-RCO IQ3_S** (`muse_glimmer`). The [pack](docs/models/muse_glimmer.md#gsq-rco-iq3_s) keeps ISTA-DASLab's GGUF blocks bit for bit, a type a tensor, with int8 activations in two scale levels and an int8 KV cache on the global layers.
- **Nemotron Cascade 3 30B A3B with 5-bit experts** (`nemotron_h`). The [pack](docs/models/nemotron_h.md#pack) keeps the LayerFit GGUF's Q5_0 and Q5_1 experts bit for bit, the Mamba-2 projections and token embedding in BF16, the shared expert, attention and head in Q8_0, and the norms, router, convolutions and recurrence vectors in FP32.
- **Hy4.1-flash GSQ-RCO IQ2_XXS** (`hy_v4_flash`). The [pack](docs/models/hy_v4_flash.md#pack) keeps ISTA-DASLab's GGUF blocks bit for bit, a type a tensor, with the release's DFly2.1 drafter; the n-gram table stays a file on the drive.

The target is one Linux workstation with **two NVIDIA GeForce RTX 3090s** (Ampere `sm_86`, 24 GiB of VRAM each), an **AMD Ryzen 9 9950X3D** and **64 GB of system RAM**. The GPUs run in tensor parallel (TP2) over PCIe with peer-to-peer access and no NVLink.

Tune kernels, the placement of weights across both GPUs and host RAM, and speculative decoding for these packs on this machine. Measure prefill and decode, compare quality with the same weights and report any regressions.

Other models and quantizations are outside the maintenance scope, even if the build still includes them. Do not add support for them or constrain a target's fast path to preserve their compatibility unless the operator explicitly expands the scope.

Keep model-specific C++/CUDA code in `src/models/<arch>/` and shared infrastructure or header-only device primitives in `src/` and `include/`. The Python server in `serve/` provides OpenAI's Chat Completions and Responses APIs and Anthropic's Messages API.

`BasinKV` is an opt-in cache mode. A model may accept `--kv basinkv` only when its architecture has an explicit, parity-tested BasinKV path. The default cache format and behavior must remain unchanged, and BasinKV must never be enabled implicitly by a profile, pack or memory-pressure fallback. Document the resident device portion, pinned-RAM requirement and quality/performance gates for every architecture that exposes the flag.

`BasinKV` is an opt-in cache mode. A model may accept `--kv basinkv` only when its architecture has an explicit, parity-tested BasinKV path. The default cache format and behavior must remain unchanged, and BasinKV must never be enabled implicitly by a profile, pack or memory-pressure fallback. Document the resident device portion, pinned-RAM requirement and quality/performance gates for every architecture that exposes the flag.

## Kernel creation and tuning

- **Isolate hot kernels per model.** Place hot `__global__` kernels (GEMV/GEMM, MoE, attention, recurrence, P2P/epilogue fusions) in `src/models/<arch>/kernels/`. Do not add model-specific fast paths to shared monoliths (`iq_kernels.cu`, `native_mmvq.cu`, `moe_mmq.cu`).
- **Restrict shared kernels to infra and `.cuh` primitives.** `src/kernels/cuda/` holds only model-agnostic infrastructure (`pair_sum`, `sampler`, `logprobs`, cold/drafter helpers). Share low-level math and P2P mechanics as header-only `__device__` functions in `include/granite/kernels/*.cuh` (no `__global__`) so each model inlines and specializes at zero runtime cost.
- **Specialize for exact geometry and quantization.** Use `constexpr` model dimensions (`n_embd`, `n_ff`, `head_dim`, TP2 halves) and only the maintained pack's weight formats. Tune tiling, register pressure, cache hints, fusions and per-TU `--use_fast_math` per model without constraining any other architecture.
- **Keep TUs fast and clean.** Split heavy template variants into separate `.cu` files (~1-2 min `nvcc` compile each). Run `tools/check_model_layering.sh` and `tools/check_cu_includes.sh`.
- **Prove every kernel change.** Require (1) parity test against double-precision CPU reference, window-position invariance and clean `compute-sanitizer`, (2) microbench (µs and achieved GB/s or TFLOP/s vs `sm_86` limits) plus same-session ABBA `granite-bench` at fixed 270 W/GPU reporting `ms/window`, `passes/s` and `tok/s` (prefill gains must not regress decode), and (3) greedy identity (bitwise-neutral) or PPL/KLD comparison (numeric changes).

## Rules

Follow [CONTRIBUTING.md](CONTRIBUTING.md) within the scope above. Its rules cover platform and model layering, one fast path, change requirements, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Read similar code and plan the architecture before writing code. Reuse existing primitives where they fit the target. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about granite.
- **No amends, no force-pushes.** Always make new commits.
- **Don't wait for GitHub CI.** Before a merge, run the steps of both jobs of `.github/workflows/ci.yml` on this machine, from a clean clone of the commit, and merge when they pass. Don't start a GitHub run by hand, and don't watch or poll one: GitHub checks `main` by itself after a push.
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval. The packs of the next rule have it.
- **Keep the latest version of every pack on Hugging Face.** Each `.granite` file that an installed profile loads, drafters included, is in
  the public repository `quant-mind/<name of the pack's folder>`. When a profile starts to use a new pack, or a pack's bytes change, upload
  it in the same piece of work:
  - Upload the pack, a model card (`README.md`: sources with their revisions, the command that serves it, the measured loss, the file's
    SHA-256) and the licenses of its sources. Leave out `PROVENANCE.md` and anything else with local paths or personal data.
  - The upload is done when the SHA-256 that the hub gives for the file is the local file's.
  - Pause it while a session measures with a quiet CPU.
  - Ask the user before deleting a repository or rewriting its history. An old version stays in the history and counts as storage.
- **Don't write tools nobody asked for.**
