# Roadmap

Open work for the maintained scope in [AGENTS.md](AGENTS.md): `qwen4exp` (GSQ-RCO IQ3_S and AutoRound W4G32),
`mistral5` (NemoChonk Nano 95B A7B GSQ-RCO IQ3_S), `muse_glimmer` (INT4 and GSQ-RCO IQ3_S), `nemotron_h` (5-bit
experts) and `hy_v4_flash` (GSQ-RCO IQ2_XXS), on two RTX 3090 cards in tensor parallel.

## BasinKV on the maintained models

Objective: `--kv basinkv` as an opt-in native CUDA implementation of
[BasinKV](https://github.com/zellige-ai/basinkv) wherever a model has an explicit, parity-tested path. Without `--kv`
nothing changes; a profile, pack or memory-pressure fallback never enables it. The resident device portion and the
pinned host RAM requirement are in each model's guide, and the parity checks are in its precision page.

| Model | KV that grows with context | `--kv` today | BasinKV |
| --- | --- | --- | --- |
| `qwen4exp` | 10 sparse-attention layers (QSA, native top-k selection); the 30 Gated DeltaNet layers keep a fixed state | `int8` (default), `basinkv` | Done: `src/models/qwen4exp/kernels/basinkv.cu`, [guide](docs/models/qwen4exp.md#sparse-kv-offload), `qwen4exp_basinkv_parity` |
| `mistral5` | 8 sparse-MQA layers with an indexer top-k; the 32 DeltaProduct layers keep a fixed state | `fp8` (default), `int8`, `basinkv` | Done: `src/models/mistral5/kernels/basinkv.cu`, [guide](docs/models/mistral5.md#kv-in-ram), `mistral5_basinkv_parity` |
| `muse_glimmer` | 13 dense global layers (4-bit cells for INT4, int8 for GSQ-RCO); the 39 sliding layers keep a 2,048-token FP16 ring | the pack's format on the cards, `basinkv` | Done: `src/models/muse_glimmer/kernels/attn.cu` and `include/granite/models/muse_glimmer/basinkv.hpp`, [guide](docs/models/muse_glimmer.md#kv-in-ram), `muse_glimmer_basinkv_parity` |
| `hy_v4_flash` | 12 sparse layers with int8 latents and BF16 turned keys; the 30 sliding layers keep their ring | `int8` (default), `basinkv` | Done: resident prefix plus mapped suffix in `src/models/hy_v4_flash/session.cpp` and its kernels, [guide](docs/models/hy_v4_flash.md#memory-and-speed), checked in `hy_v4_flash_prompts_parity` |
| `nemotron_h` | 6 attention layers (FP16); the 23 Mamba-2 states are fixed | no `--kv` flag | Not implemented; the attention cache stays FP16 |

## Model kernel specialization

The two-layer boundary is in place and checked by `tools/check_model_layering.sh` and `tools/check_cu_includes.sh`:

- **Shared layer:** model-agnostic infrastructure in `src/kernels/cuda/`, `src/prefill/` and header-only `__device__`
  primitives in `include/granite/kernels/`. See [CONTRIBUTING.md](CONTRIBUTING.md#code-structure) and
  [adding a model](docs/adding-a-model.md#kernels).
- **Per-model layer:** each maintained model owns its hot GEMV/GEMM, MoE, attention, recurrence and P2P/epilogue kernels
  in `src/models/<arch>/kernels/`, with its dimensions and pack formats fixed at compile time. The shared GGUF-format
  library (`kernels_legacy_gguf`) is built only for `inkling2` and `qwen4exp`; `mistral5`, `muse_glimmer`, `nemotron_h`
  and `hy_v4_flash` compile none of it.

Open cleanup: `qwen4exp` still includes five legacy shared headers (`bf16_gemv`, `expert_halves`, `native_mmvq`,
`nvfp4_planes`, `window_gemm`) and links `kernels_legacy_gguf` and `window_gemm`. Retiring those is the remaining kernel
isolation item in its prompt, dense and drafter paths.

## Validation gates

Every kernel change follows the checks in [CONTRIBUTING.md](CONTRIBUTING.md#what-every-change-must-include): a parity
test against the double-precision CPU reference (plus window-position invariance and `compute-sanitizer`), a microbench
and same-session ABBA `granite-bench` at fixed 270 W/GPU reporting `ms/window`, `passes/s` and `tok/s` (prefill gains
must not regress decode), and greedy identity or PPL/KLD against the previous build. Keep every `.cu` to about one to two
minutes alone (`nvcc --time`) and the docs within the 300-line limit.
