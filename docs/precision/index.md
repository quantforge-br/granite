# Precision

Each model has one page for what it computes in and what each rounding costs. The method is shared.

- [Inkling 2 Mini](inkling2.md): weights, stages, the attention caches and quality against its reference (the release with
  its experts dequantized to BF16, not a true BF16 model).
- [Qwen4-35B-A3B](qwen4exp.md) covers mixed IQ projections, the Q8_0 table and comparison with IQ3_S.
- [How quality is measured](quality.md): the gate, the BF16 references, greedy identity and reproduction commands.
