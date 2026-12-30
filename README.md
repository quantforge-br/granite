# granite

granite is a local inference engine tuned for one GPU generation: NVIDIA RTX 30-series Ampere (`sm_86`, specifically two
RTX 3090 cards with peer-to-peer access over PCIe) on Linux. It is a fork of
[Basalt](https://github.com/jesdga95/basalt) (upstream main `34f4c3bb`, v0.5.6). The server speaks OpenAI's Chat
Completions and Responses APIs and Anthropic's Messages API.

## Supported models

The codebase builds six architectures (`-DGRANITE_MODELS=all`, or a semicolon list; default `maintained`, the five
below). Active maintenance and tuning ([AGENTS.md](AGENTS.md)) focus on five models and quantizations:

- **Qwen4-35B-A3B** (`qwen4exp`): hybrid 40-layer Gated DeltaNet + sparse attention MoE, targeting the GSQ-RCO IQ3_S
  pack and the AutoRound W4G32 one (int4 experts), both with a Q8_0 n-gram table, DFlash 2 drafting, `--kv int8|basinkv`,
  and vision in the engine (`--vision dynamic`) or in the sidecar (`--vision cpu`), with video input for its vision modes.
- **NemoChonk Nano 95B A7B** (`mistral5`): Mistral 5 hybrid MoE with GSQ-RCO IQ3_S routed experts and an MXFP6 trunk,
  two cards in tensor parallel, optional external DFlash 2 drafter (`--drafter`), in-engine vision (`--vision dynamic`,
  the pack's encoder or a Pixtral `--mmproj`), and runtime residual edits (`--edit`).
- **Muse Glimmer 1.5 30B** (`muse_glimmer`): dense 52-layer INT4 model running its trained 4-bit weight / int8
  activation / 4-bit global KV arithmetic on two cards in tensor parallel, with DFlash 2 tree drafting, in-engine
  vision (`--vision dynamic`) and runtime residual edits (`--edit`). Also runs the GSQ-RCO IQ3_S GGUF, a type a tensor.
- **Nemotron Cascade 3 30B A3B** (`nemotron_h`): hybrid of 23 Mamba-2, 6 attention and 23 MoE layers with 5-bit experts and
  a BF16 Mamba, two cards in tensor parallel, optional external DFlash 2 drafter (`--drafter`). Text only.
- **Hy4.1-flash GSQ-RCO IQ2_XXS** (`hy_v4_flash`): mixture of 512 experts a layer at 1 to 3 bits, with sliding-window and sparse
  attention, four residual streams and an n-gram table read from the drive (`--engram`), two cards in tensor parallel, DFly2.1 drafter in
  the pack, and pictures through `--vision dynamic` (encoder on the CPU). No video.

The build also retains **Inkling 2 Mini** (`inkling2`, NVFP4-DQ8 pack and `inkling2_loop` GGUFs, DSpark drafter,
`--vision dynamic`), which is outside the active maintenance scope.

Full comparison and per-model guides: [models](docs/models/index.md).

## Hardware target

- 2x RTX 3090 (24 GiB, ~936 GB/s, 82 SMs, 6 MB L2), PCIe Gen4 x8/x8, P2P over PCIe (no NVLink).
- The build targets `sm_86` only; other CUDA architectures and backends are refused.
- CUDA 13.0 or newer, CMake 3.24+, GCC 13+, Python 3.10+.

## Quick start

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGRANITE_MODELS=all
cmake --build build -j            # bin/granite, bin/granite-bench, bin/granite-vision
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bin/granite serve models/MODEL.granite --gpu 0,1
```

The server listens on `127.0.0.1`. See [building](docs/building.md) for model selection and tests,
[models](docs/models/index.md) for pack conversion and per-model flags, and [configuration](docs/configuration/index.md)
for every setting.

Planned work: [roadmap](ROADMAP.md).

A `.granite` pack is upstream Basalt's container under granite's names. The engine refuses a `.basalt` pack;
`tools/migrations/pack_to_granite.py` converts one once, without a download ([model file](docs/model-file.md)).

## Credits

- **Code:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), which granite forks;
  [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT);
  [Infernix](https://github.com/Wallawalla47/Infernix) (Ian Ranson and contributors, Apache-2.0), whose kernels are
  adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); and ideas from
  [NInfer](https://github.com/Neroued/ninfer). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## License

MIT, see [LICENSE](LICENSE).
