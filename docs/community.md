# Community runs

`docs/community/benchmarks.json` holds benchmark runs submitted by users, all taken with the same preset so the rows compare.
The rows submitted to upstream Basalt before the fork, of its models and cards, are kept in the
[upstream archive](archive/upstream-basalt/README.md); upstream's page,
[basalt.jgulfo.com/community](https://basalt.jgulfo.com/community/), reads upstream's copy of the file, not granite's.

The file is `{"preset": "granite-bench --community", "runs": [...]}`. Every row has `submitter`, `date` (`YYYY-MM-DD`),
`commit` (7 to 40 hex digits), `preset`, `model` (one of the names `tools/check_benchmarks.py` lists), `gpus` (a non-empty list
of objects with `name`, `vram_gib` and `power_w`, optionally `pcie` and `h2d_gbps`), `ram_gib`, `os` (`Linux`), `quant`, `kv`
(one of `fp16`, `int8`, `int4`, `q4_0`, `k8v4`, `fp8+fp4`, `fp8`), `prefill_16k_tps`, `prefill_64k_tps` and `decode_tps`.
Optional keys are `notes` (at most 200 characters), `cpu` (at most 80 characters), `ram_gbps`,
`engine_args` (at most 300 characters) and the per-fixture `decode_conv_tps`, `decode_struct_tps`, `decode_prose_tps`,
`accept_*_pct` (0 to 100) and `draft_len_*` fields below. `python3 tools/check_benchmarks.py docs/community/benchmarks.json`
checks the file and its canonical format.

The names `prefill_16k_tps` and `prefill_64k_tps` refer to one and four copies of the fixture body.
The tokenizer determines how many tokens each copy contains. The engine also reads the prefix, four random
token IDs and the suffix. For example, the Muse Glimmer fixture at `-p 16384` has 14,682 input tokens
(151 + 4 + 14,511 + 16). In regular `granite-bench -o json` output, `depth_tokens` gives the nominal depth
and `prompt_tokens` gives the length of the entire input.

## Add your run

1. Stop any running granite server (the GPUs must be free), then run `granite-bench --community --model PACK`. It starts
   its own engine (three times, once per measurement), shows the load progress on stderr while each one starts, adds its row
   to `docs/community/benchmarks.json` and prints it. It uses every visible sm_86 card (`--gpu auto`): two alike cards run
   tensor parallel, and `CUDA_VISIBLE_DEVICES=0` gives a single-card row of a model that runs on one. The preset takes no
   engine flag, so only a drafter in the pack drafts.
2. `--submitter NAME` is required: the name you want shown (one name with no spaces, up to 40 characters; it is not verified). `notes` (up to 200 characters) is optional and added by hand.
3. Review the row in `docs/community/benchmarks.json`, commit it and open a pull request. If the file already has a row of your setup (see below), the bench replaces that row in place, keeps its `notes` and says so; check the notes still apply. If the bench could not write the file, it prints the row and says where to paste it.

The row records `model` (the name the model's adapter reports for the pack's architecture, `Inkling-2-Mini` for one, not
its file name), `quant` and `kv`, the KV cache format the run used: the preset passes `--kv int8` where the model takes
it, else the format the model's adapter names for community rows, else the model's default (`fp16` for Nemotron Cascade,
the pack's own `int4` or `int8` for Muse Glimmer). Rows of different models are not comparable. For a GGUF, `quant` is the
part of the file name after its `general.basename` (`Inkling-2-Mini-UD-Q4_K_XL.gguf` records `Q4_K_XL`,
`Inkling-2-Mini-GSQ-RCO-IQ3_XS.gguf` records `GSQ-RCO-IQ3_XS`), since a GGUF's metadata does not name its mix. For a pack,
`meta.routed_experts.main` names the quantization when the converter wrote it (NemoChonk Nano's migration does); otherwise
`quant` is the last word of the pack's name after leading `NVIDIA-` or `UD-` prefixes, when that word carries a digit
(`NVFP4`, `Q4_K_M`, `IQ1_M`), or the adapter's `community_quant` when it has one (`NVFP4` for Inkling 2 Mini, `INT4` for
Muse Glimmer, `Q5` for Nemotron Cascade), and `unknown` when neither does.

The bench refuses a row when the engine reports experts read from the SSD, or does not report where its experts live. No
model reads them from there: Inkling 2 Mini keeps those the cards have no room for in page-locked RAM, the others hold every
expert on the cards, and Muse Glimmer has none.

Optional fields, recorded by `--community` before the engine starts (`granite-bench --hardware` prints them alone):

- `cpu`: the processor and its physical core count, e.g. "AMD Ryzen 9 9950X, 16 cores".
- `ram_gbps`: host RAM read speed in GB/s, one thread per physical core streaming a 2 GiB buffer, best of several passes.
- per GPU, `pcie`: the link as the driver reports it, e.g. "4.0 x16": the maximum generation (the current one drops at idle) and the current width (the maximum width is the card's, not the slot's, so a slot shared between two cards reads x8).
- per GPU, `h2d_gbps`: pinned host-to-device copy speed in GB/s, best of several 256 MiB copies.

Optional fields, recorded by `--community` from the same three decode requests (rows from before they existed lack them; `decode_tps` keeps its meaning, so old and new rows compare):

- `decode_conv_tps`, `decode_struct_tps`, `decode_prose_tps`: that fixture's generated tokens over its decode time. `decode_tps` stays the sum of the three fixtures' tokens over the sum of their decode times (token-weighted, not the mean of these three).
- `accept_conv_pct`, `accept_struct_pct`, `accept_prose_pct`: draft tokens the model accepted over draft tokens it offered, in percent, and `draft_len_conv`, `draft_len_struct`, `draft_len_prose`: the mean number of draft tokens offered per decode window. Both are left out for a fixture the model did not draft in.
- `engine_args`: the arguments the preset passed the engine, without the model path (at most 300 characters).

The bench writes the file in the house format. After a hand edit, run `python3 tools/check_benchmarks.py --fix docs/community/benchmarks.json`; it rewrites the file in the house format and validates it. CI runs the same checker without `--fix` and fails on any other format. A benchmark-only pull request skips the full build.

One row per setup: the checker refuses a row whose submitter (ASCII letters compared without case), model, quant, every GPU (name, VRAM, power limit, in that order), CPU, RAM size and system all match an earlier row. A field one of the two rows lacks counts as matching, so rows from before a field existed still match. The KV format is not compared. To change a run, update the earlier row (`--community` does this itself); do not add another.
