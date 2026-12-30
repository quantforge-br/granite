# Precision

Each model documents what it computes in and what each rounding costs. The gate method is shared.

- [Qwen4-35B-A3B](qwen4exp.md): GSQ-RCO mixed IQ projections, the Q8_0 n-gram table, exact sparse selection, and paired
  validation against llama.cpp.
- [NemoChonk Nano 95B A7B](mistral5.md): IQ3_S routed experts, MXFP6 trunk, the FP8, int8 and `basinkv` caches, the loss
  against the release, kernel parity and greedy identity across the paths, and residual edit smoke runs.
- [Muse Glimmer 1.5 30B](muse_glimmer.md): release 4-bit weights, per-token int8 activations, 4-bit global KV cells,
  what two cards round, teacher-forced comparison against exact reference arithmetic, and both packs' loss against BF16.
- [Nemotron Cascade 3 30B A3B](nemotron_h.md): 5-bit experts, 11-bit Mamba, int8 activations in groups of 32, and the loss
  against BF16.
- [Hy4.1-flash](hy_v4_flash.md): the GSQ-RCO IQ2_XXS blocks, int8 latents, FP16 exchanges, the opt-in `basinkv` suffix, and the loss
  against the same weights in FP32 and against BF16.
- [Inkling 2 Mini](inkling2.md): weights, stages, the attention caches and quality against its reference (the release
  with its experts dequantized to BF16, not a true BF16 model).
- [How quality is measured](quality.md): the gate, the BF16 references, greedy identity and reproduction commands.
