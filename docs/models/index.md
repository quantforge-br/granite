# Models

A model is one `.granite` file (Inkling 2 Mini also opens llama.cpp GGUFs directly). The server reads the architecture
from the file and picks the chat format, tool syntax and thinking switch. granite builds `qwen4exp`, `mistral5`,
`muse_glimmer` and `nemotron_h` by default and `inkling2` on request (`-DGRANITE_MODELS=all`; see
[building](../building.md#models-in-the-build)); several packs can share one address ([router](../configuration/models.md)).

Active maintenance covers `qwen4exp` (GSQ-RCO IQ3_S and AutoRound W4G32), `mistral5`, `muse_glimmer`, and `nemotron_h` ([AGENTS.md](../../AGENTS.md)).
`inkling2` remains buildable but is outside active maintenance.

| | Inkling 2 Mini | Qwen4-35B-A3B | Muse Glimmer 1.5 30B | NemoChonk Nano 95B A7B | Nemotron Cascade 3 30B A3B |
| --- | --- | --- | --- | --- | --- |
| Architecture id | `inkling2` | `qwen4exp` | `muse_glimmer` | `mistral5` | `nemotron_h` |
| Packs | `Inkling-2-Mini-NVFP4-DQ8` (`.granite` or GGUF, [guide](inkling2.md#pack)), and `GSQ-RCO IQ3_S`, its GGUF as it is ([guide](inkling2.md#gsq-rco)) | `GSQ-RCO IQ3_S` hybrid pack ([guide](qwen4exp.md#gsq-rco-iq3_s)), and `AutoRound W4G32`, the same with int4 experts ([guide](qwen4exp.md#autoround-w4g32)) | `Muse-Glimmer-1.5-30B-INT4`, built from the release and its assistant ([guide](muse_glimmer.md#pack)), and `GSQ-RCO IQ3_S`, from its GGUF ([guide](muse_glimmer.md#gsq-rco-iq3_s)) | NemoChonk Nano `.granite` packs with GSQ-RCO IQ3_S routed experts and an MXFP6 trunk ([guide](mistral5.md#pack)) | 5-bit experts (LayerFit Q5_0 and Q5_1), BF16 Mamba, the rest Q8_0 ([guide](nemotron_h.md#pack)) |
| Layers, experts | 24 visited 48 times a token (core of 12 run three times; 4 full attention, 20 sliding-window); 128 per layer, top-8 | 40 (30 Gated DeltaNet, 10 sparse attention); 256 per layer, top-8, and a shared expert | 52 (13 global attention, 39 sliding-window); dense | 40 mixers (32 DeltaProduct, 8 sparse MQA attention), 28 with routed experts; 512 per layer, top-10, and a shared expert | 52 (23 Mamba-2, 6 attention, 23 MoE); 128 per MoE layer, top-6, and a shared expert |
| Context | default 8,192; `--max-context` up to 1,048,576 | default 8,192; up to 262,144 on one 24 GB card (`head_i4`, `--spec 0`), tested to 524,288 on two | default 8,192; up to 1,048,576 | default 8,192; up to 1,048,576 | default 8,192; up to 1,048,576 |
| Drafting | DSpark drafter in the pack or `--drafter`, which also takes a DFlash 2 file ([guide](inkling2-drafting.md)); `--spec` default 8 | DFlash 2 drafter in the pack; `--spec` default 8 | DFlash 2 drafter in the pack (path and tree, [guide](muse_glimmer-drafting.md)); `--spec` default 16 | External DFlash 2 drafter (`--drafter`); `--spec` default 8 with it, 0 without | External DFlash 2 drafter (`--drafter`); `--spec` default 8 with it, 0 without |
| Chat, tools, thinking | yes; JSON tool calls | yes; Qwen4 encoder, `<tool_call>` XML calls | yes; messages by recipient, `<atem:function_calls>` calls | yes; `[TOOL_CALLS]` calls and `[THINK]` reasoning | yes; the release's template, `<tool_call>` XML calls |
| Reasoning effort | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or 1 to 100 | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | `low`, `medium`, `high`, `xhigh`; `none` and `minimal` map to `low`, `max` to `xhigh` | `low`, `high`, `max`; `none` and `minimal` map to `low`, `medium` to `high`, `xhigh` to `max` | none: thinking is on or off |
| Images | `--vision dynamic` | `--vision dynamic` (in the engine) or `--vision cpu` (`granite-vision` sidecar) | `--vision dynamic` | `--vision dynamic` (the pack's encoder or a Pixtral `--mmproj`) | no |
| Video | no | yes (`--video-max-tokens`) | no | no | no |
| `--kv` | `fp16` (default), `fp8`, `int8` | `int8` (default), `basinkv` | the pack's: 4-bit global (INT4) or int8 global (IQ3_S) / FP16 sliding (no flag), `basinkv` ([KV in RAM](muse_glimmer.md#kv-in-ram)) | `fp8` (default), `int8`, `basinkv` | FP16, always (no flag) |
| Cards | one `sm_86` card (experts in RAM if needed), or two alike cards in TP2 ([GPUs](../configuration/gpus.md#two-cards)) | one `sm_86` card, or two alike cards in TP2 ([guide](qwen4exp.md#two-cards)); Q8_0 n-gram rows can span both cards and RAM | two alike cards in TP2, always ([guide](muse_glimmer.md#two-cards)) | two alike cards in TP2, always; `--expert-mode peer` (default) or `tp` ([guide](mistral5.md#two-cards)) | two alike cards in TP2, always ([guide](nemotron_h.md#two-cards)) |
| Residual edits | no | packed (`residual_edit` section) | runtime `--edit` / `--edit-strength` | runtime `--edit` / `--edit-strength`, or a packed `residual_edit` section | no |
| Parallel slots | yes, batched (not measured) | yes, one slot's window at a time (not measured) | no | no | no |
| Prompt skip | no | no | no | no | no |
| Idle sleep, wake | yes | no (the engine refuses `SLEEP`) | no (the engine refuses `SLEEP`) | no (the engine refuses `SLEEP`) | no (the engine refuses `SLEEP`) |
| `granite-bench --quality` | yes | yes, against the BF16 release ([precision](../precision/qwen4exp.md#against-the-bf16-release)) | no BF16 base; teacher-forced against exact reference arithmetic ([precision](../precision/muse_glimmer.md#validation)) | no BF16 base; `mistral5_quality` scores a pack against the release ([precision](../precision/mistral5.md#against-the-release)) | `nemotron_h_quality` scores a pack against a BF16 base of llama.cpp ([precision](../precision/nemotron_h.md#against-bf16)) |
| Guide | [guide](inkling2.md) | [guide](qwen4exp.md) | [guide](muse_glimmer.md) | [guide](mistral5.md) | [guide](nemotron_h.md) |
| Precision | [precision](../precision/inkling2.md) | [precision](../precision/qwen4exp.md) | [precision](../precision/muse_glimmer.md) | [precision](../precision/mistral5.md) | [precision](../precision/nemotron_h.md) |
