# Precision

Each model documents what it computes in and what each rounding costs. The gate method is shared.

- [Qwen4-35B-A3B](qwen4exp.md): GSQ-RCO mixed IQ projections, the Q8_0 n-gram table, exact sparse selection, and paired
  validation against llama.cpp.
- [NemoChonk Nano 95B A7B](../models/mistral5.md#validation): IQ3_XXS routed experts, MXFP6 trunk, runtime residual edit
  smoke validation (BF16 reference pending).
- [Muse Glimmer 1.5 30B](../models/muse_glimmer.md#measured): release 4-bit weights, per-token int8 activations, 4-bit
  global KV cells, and teacher-forced comparison against exact reference arithmetic.
- [Inkling 2 Mini](inkling2.md): weights, stages, the attention caches and quality against its reference (the release
  with its experts dequantized to BF16, not a true BF16 model).
- [How quality is measured](quality.md): the gate, the BF16 references, greedy identity and reproduction commands.
