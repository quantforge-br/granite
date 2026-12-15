# Models

A model is one `.granite` file. The server reads the architecture from the file and picks the chat format, tool syntax and thinking switch. granite builds Inkling 2 Mini by default and Qwen4-35B-A3B on request ([building](../building.md#models-in-the-build)); several packs can share one address ([router](../configuration/models.md)). What it supports:

| | Inkling 2 Mini | Qwen4-35B-A3B (experimental) |
| --- | --- | --- |
| Architecture id | `inkling2` | `qwen4exp` |
| Packs | `Inkling-2-Mini-NVFP4-DQ8`, built from the official release or converted once from upstream's [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) `.basalt` ([guide](inkling2.md#pack)) | `Qwen4-35B-A3B-NVFP4`, Basalt's pack with its container renamed ([guide](qwen4exp.md#pack)) |
| Layers, experts | 24 visited 48 times a token (a core of 12 run three times; 4 full attention, 20 sliding-window); 128 per layer, top-8 | 40 (30 Gated DeltaNet, 10 sparse attention); 256 per layer, top-8, and a shared expert |
| Context | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; up to 245,760 on a 24 GB card, 262,144 on two |
| Drafting | DSpark drafter in the pack, on; `--spec` default 8 | DFlash 2 drafter in the pack, on; `--spec` default 8 |
| Chat, tools, thinking | yes; JSON tool calls | yes; Qwen4's encoder, `<tool_call>` XML calls |
| Reasoning effort | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or 1 to 100 | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| Images | `--vision dynamic` only | no |
| Video | no | no |
| `--kv` | fp16 (default), fp8 | int8 |
| Cards | one sm_86 card, experts in RAM when the context needs their room; or two alike cards as one tensor-parallel pair ([GPUs](../configuration/gpus.md#two-cards)) | one sm_86 card, or two alike cards in tensor parallel ([guide](qwen4exp.md#two-cards)); Q8_0 n-gram rows can span both cards and RAM |
| Parallel slots | not measured | no |
| Lossy flags | none | none |
| Prompt skip | no | no |
| Idle sleep, wake | yes | not measured |
| `granite-bench --quality` | yes | no |
| Guide | [guide](inkling2.md) | [guide](qwen4exp.md) |
| Precision | [precision](../precision/inkling2.md) | Basalt's pack as it ships |
