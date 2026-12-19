# AGENTS.md

Granite is a local inference engine forked from Basalt. Specialize inference for the exact model, weight quantization and hardware in use. The goal is to maximize end-to-end performance while preserving correctness and model quality.

## Current support scope

Maintain these models:

- **Qwen4-35B-A3B GSQ-RCO IQ3_S** (`qwen4exp`). Both the base and Uncensored profiles use this quantization. The [hybrid pack](docs/models/qwen4exp.md#gsq-rco-iq3_s) pairs mixed IQ expert weights with a Q8_0 n-gram table.
- **NemoChonk Nano 95B A7B** (`mistral5`), the Mistral 5 pack with its routed experts in tensor parallel.
- **Muse Glimmer 1.5 30B INT4** (`muse_glimmer`). The pack keeps the release's 4-bit weights bit for bit, in groups of 256, and the engine runs the trained arithmetic: int8 activations per token (a card rounds its half of a row the cards split by that half's own largest value) and a 4-bit KV cache on the global layers.

The target is one Linux workstation with **two NVIDIA GeForce RTX 3090s** (Ampere `sm_86`, 24 GiB of VRAM each), an **AMD Ryzen 9 9950X3D** and **64 GB of system RAM**. The GPUs run in tensor parallel (TP2) over PCIe with peer-to-peer access and no NVLink.

Tune kernels, the placement of weights across both GPUs and host RAM, and speculative decoding for these packs on this machine. Measure prefill and decode, compare quality with the same weights and report any regressions.

Other models and quantizations are outside the maintenance scope, even if the build still includes them. Do not add support for them or constrain a target's fast path to preserve their compatibility unless the operator explicitly expands the scope.

Keep model-specific C++/CUDA code in `src/models/<arch>/` and shared primitives in `src/` and `include/`. The Python server in `serve/` provides the OpenAI and Anthropic APIs.

## Rules

Follow [CONTRIBUTING.md](CONTRIBUTING.md) within the scope above. Its rules cover platform and model layering, one fast path, change requirements, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Read similar code and plan the architecture before writing code. Reuse existing primitives where they fit the target. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about granite.
- **No amends, no force-pushes.** Always make new commits.
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**
