# Models

A model is one `.granite` file. The server reads the architecture from the file and picks the chat format, tool syntax and thinking switch. granite builds Inkling 2 Mini by default and Qwen4-35B-A3B and Muse Glimmer 1.5 30B on request ([building](../building.md#models-in-the-build)); several packs can share one address ([router](../configuration/models.md)). What it supports:

| | Inkling 2 Mini | Qwen4-35B-A3B (experimental) | Muse Glimmer 1.5 30B |
| --- | --- | --- | --- |
| Architecture id | `inkling2` | `qwen4exp` | `muse_glimmer` |
| Packs | `Inkling-2-Mini-NVFP4-DQ8`, built from the official release or converted once from upstream's [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) `.basalt` ([guide](inkling2.md#pack)) | `Qwen4-35B-A3B-NVFP4`, Basalt's pack with its container renamed ([guide](qwen4exp.md#pack)) | `Muse-Glimmer-1.5-30B-INT4`, built from the release and its assistant ([guide](muse_glimmer.md#pack)) |
| Layers, experts | 24 visited 48 times a token (a core of 12 run three times; 4 full attention, 20 sliding-window); 128 per layer, top-8 | 40 (30 Gated DeltaNet, 10 sparse attention); 256 per layer, top-8, and a shared expert | 52 (13 global attention, 39 sliding-window); dense |
| Context | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; up to 245,760 on a 24 GB card, 262,144 on two | default 32,768; up to 1,048,576 |
| Drafting | DSpark drafter in the pack, on; `--spec` default 8 | DFlash 2 drafter in the pack, on; `--spec` default 8 | DFlash 2 drafter in the pack, on; `--spec` default 16 |
| Chat, tools, thinking | yes; JSON tool calls | yes; Qwen4's encoder, `<tool_call>` XML calls | yes; messages by recipient, `<atem:function_calls>` calls |
| Reasoning effort | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or 1 to 100 | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | `low`, `medium`, `high`, `xhigh`; `none` and `minimal` are `low`, `max` is `xhigh` |
| Images | `--vision dynamic` only | no | no |
| Video | no | no | no |
| `--kv` | fp16 (default), fp8 | int8 | the trained 4-bit cells, no flag |
| Cards | one sm_86 card, experts in RAM when the context needs their room; or two alike cards as one tensor-parallel pair ([GPUs](../configuration/gpus.md#two-cards)) | one sm_86 card, or two alike cards in tensor parallel ([guide](qwen4exp.md#two-cards)); Q8_0 n-gram rows can span both cards and RAM | two alike cards in tensor parallel, always ([guide](muse_glimmer.md#two-cards)) |
| Parallel slots | not measured | no | no |
| Lossy flags | none | none | none |
| Prompt skip | no | no | no |
| Idle sleep, wake | yes | not measured | not measured |
| `granite-bench --quality` | yes | no | no |
| Guide | [guide](inkling2.md) | [guide](qwen4exp.md) | [guide](muse_glimmer.md) |
| Precision | [precision](../precision/inkling2.md) | Basalt's pack as it ships | the release's own 4-bit weights and int8 rows |
