# Example configurations

Start with `bin/granite serve --config config.json`. Model paths are relative to the file. Settings: [configuration](index.md).

## Qwen4-35B-A3B on two cards

```json
{
  "version": 2,
  "models": [{ "model": "Qwen4-35B-A3B-GSQ-RCO-IQ3_S.granite", "gpu": "0,1", "kv": "int8", "max-context": 262144, "vision": "cpu" }],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Both cards run every layer ([guide](../models/qwen4exp.md#two-cards)). The packed DFlash 2 drafter is on by default, and the
`granite-vision` sidecar reads images on the CPU ([images](../models/qwen4exp.md#images)). `"kv": "basinkv"` keeps the attention
cache in page-locked RAM instead ([sparse KV offload](../models/qwen4exp.md#sparse-kv-offload)).

## NemoChonk Nano 95B A7B

Like the first, with the Mistral 5 pack, `"kv": "fp8"` and `"vision": "dynamic"` (the encoder runs in the engine). Every
expert is split across both cards. The pack carries no drafter: `"drafter": "drafter.granite"` adds the
converted DFlash 2 file ([drafting](../models/mistral5.md#drafting)). `"kv": "basinkv"` keeps most of the attention cache in
page-locked RAM, for contexts the cards have no room for ([KV in RAM](../models/mistral5.md#kv-in-ram)). Two cards and one slot
only.

## Muse Glimmer 1.5 30B

Like the first, with the Muse Glimmer pack, no `kv` key (its KV format is fixed), and `"vision": "dynamic"` with
`"mmproj"` naming Meta's projector file for pictures ([images](../models/muse_glimmer.md#images)). Two cards and one
slot only.

## Nemotron Cascade 3 30B A3B

Like the first, with the Nemotron pack, no `kv` and no `vision` key, and `"drafter": "drafter.granite"` naming the converted
DFlash 2 file ([drafting](../models/nemotron_h.md#drafting)). Two cards and one slot only.

## Hy4.1-flash

Like the first, with the Hy4.1-flash pack, no `kv` and no `vision` key, and `"engram": "Hy4.1-flash-Engram-BF16.gguf"` naming the
[n-gram table](../models/hy_v4_flash.md#the-n-gram-table), which it cannot start without. Two cards and one slot only.

## Inkling 2 Mini on one card

`inkling2` is outside the maintained scope. On one card every expert sits on the card while the context leaves room; past that
the least routed go to page-locked RAM and the CPU computes them ([guide](../models/inkling2.md#memory)).

```json
{
  "version": 2,
  "models": [{ "model": "Inkling-2-Mini-NVFP4-DQ8.granite", "gpu": "0", "max-context": 65536, "vision": "dynamic" }],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Several models: [models and the router](models.md).
