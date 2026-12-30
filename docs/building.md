# Building and testing

The build commands are in the [README](../README.md). Requirements: [platforms](platforms.md).

## What is in the repository

- `src/`, `include/`: the engine (`granite`, `granite-bench`) and its libraries; `tools/vision/`: the `granite-vision`
  sidecar, built with the same CMake project.
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converters (`tools/convert/convert.py` builds the Inkling 2 Mini, Muse Glimmer, Nemotron Cascade 3 and Hy4.1-flash packs from
  their releases; `gsq_pack.py` builds the Qwen4 GSQ-RCO IQ3_S hybrid pack, `gptq_pack.py` makes the W4G32 one from it with an
  int4 checkpoint's experts, `residual_edit.py` adds a Qwen4 pack's residual edit, `mistral5_dflash2.py` writes
  NemoChonk Nano's drafter file, `inkling2_dflash2.py` Inkling 2 Mini's DFlash 2 one, `nemotron_h_dflash2.py` Nemotron Cascade 3's), the [migrations](../tools/migrations/README.md), the `.granite` reader
  (`model_file.py`; `model_file.py verify FILE` checks every section against its SHA-256), the gate-row report and diff
  (`ppl_gate.py --report`, `--diff`) and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts granite uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/granite/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## Models in the build

granite includes six architectures: Inkling 2 Mini (`inkling2`), Qwen4-35B-A3B (`qwen4exp`), NemoChonk Nano 95B A7B
(`mistral5`), Muse Glimmer 1.5 30B (`muse_glimmer`), Nemotron Cascade 3 30B A3B (`nemotron_h`), and Hy4.1-flash (`hy_v4_flash`). `-DGRANITE_MODELS` is
`maintained` (the default: `qwen4exp`, `mistral5`, `muse_glimmer`, `nemotron_h` and `hy_v4_flash`), `all`, or a semicolon list of architecture ids; Inkling 2 Mini needs `all` or
`inkling2` in the list. An unknown id or an empty list stops the configure and names the valid ids. A pack of an
architecture the build left out fails at load: no model adapter is registered for it. The GGUF-format kernels
(`kernels_legacy_gguf`) and their tests are built only when `inkling2` or `qwen4exp` is in the set, and the IQ expert
kernels among them (`iq_kernels.cu`) only with `inkling2`.

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Tests are labelled `cpu` or `gpu`: the kernel parity tests need the card, `ctest --test-dir build -L cpu` runs the rest.
- Server tests, after `pip install -r requirements-test.txt`: `python -m pytest serve/tests -q -n 8 --dist loadfile`, or in
  one process `python -m unittest discover -s serve/tests -t .`.
- Tokenizer parity: register `tokenizer_parity` with `-DGRANITE_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

`granite-bench` reads its prompts from `data/bench` beside its `bin/` folder, from the model's own `data/bench/<arch>`
when there is one; `--fixtures DIR` names another folder.
