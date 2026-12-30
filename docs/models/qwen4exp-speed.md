# Qwen4-35B-A3B speed

Measurements for the [Qwen4-35B-A3B](qwen4exp.md) packs.

`granite-bench` on two RTX 3090s at 270 W each, `--kv int8`, seed 42, each figure the mean of two processes in ABBA order:

| | GSQ-RCO IQ3_S | AutoRound W4G32 |
| --- | ---: | ---: |
| 16k prompt, `--spec 8` (tok/s) | 13,121 | 14,994 |
| 64k prompt, `--spec 8` (tok/s) | 12,812 | 14,582 |
| Decode, `--spec 0`: conversation, structured, prose (tok/s) | 268, 429, 257 | 285, 466, 272 |
| Decode, `--spec 8`: conversation, structured, prose (tok/s) | 436, 890, 359 | 464, 966, 401 |
| Window at `--spec 8`: conversation, structured, prose (ms) | 6.36, 8.08, 5.91 | 5.78, 7.36, 5.51 |
| Tokens a window at `--spec 8` | 2.77, 7.19, 2.12 | 2.68, 7.11, 2.21 |

A window is 7% to 9% shorter with W4G32 and a prompt reads 14% faster. The packs write different texts, so three fixtures
do not compare their acceptance. Over 569 paired prompts sampled at temperature 1, thinking off and on and up to 96k tokens
of context, W4G32 kept as many drafts: 2.76 tokens a window against 2.75, a mean paired change of +0.7% (95% interval −0.4%
to +1.9%), with the stock drafter in both and before the changes below.

Prompts of the same kind, 574 for each pack and up to 96k tokens, before and after the hyper-connections took larger tiles
and FP16 shares and the window's plan became records:

| | GSQ-RCO IQ3_S Uncensored | AutoRound W4G32 |
| --- | ---: | ---: |
| Window (ms) | 7.12 → 6.59 | 6.76 → 6.08 |
| Decode (tok/s) | 414 → 441 | 431 → 477 |
| Prompt (tok/s) | 10,720 → 11,978 | 12,260 → 13,905 |
| Tokens a window, mean paired change (95% interval) | +0.0% (−1.4% to +1.4%) | +1.6% (−0.04% to +3.3%) |

W4G32 before and after the prompt's FP16 and int8 products, the drafter's own block kernels and the launches beside a
window's: a window at `--spec 8` takes 5.73 → 5.47 ms in conversation and 7.28 → 6.88 ms in structured text, and a prompt
of 33,323 tokens reads at 15,270 → 18,826 tok/s at `--spec 0`. The tables above are older than these changes.

A cold prompt of 500,000 tokens read at 12,000 tok/s with W4G32 and 10,700 tok/s with IQ3_S before them, with
`--max-context 524288`.
