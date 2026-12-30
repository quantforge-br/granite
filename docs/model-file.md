# `.granite` model file

One file holds everything the engine and the server load for a model: weights, tokenizer and chat template (when used),
optional drafter (`dspark` or `dflash2`), optional vision projector, optional packed `residual_edit`, and GGUF metadata
with default sampling. Flags and expert profiles are not stored in the file.

- **Layout:** a 64 KiB header (magic `GRANITMF`, version 2, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB. Authoritative: [model_format.hpp](../include/granite/core/model_format.hpp).
- **Versions:** the engine reads version 2 only. An upstream Basalt pack (`.basalt`, magic `BASALTMF`) is the same container
  under other names: the engine refuses it, and [tools/migrations/pack_to_granite.py](../tools/migrations/README.md) writes
  the `.granite` from it once, without a download. What changed: [file format changes](granite-file-changelog.md).
- **Optional architecture sections:** `dense_i8`, `head_i8` or `head_i4`, `hc_fp8`, `dflash2`, `residual_edit` (a rank-2
  projection-basis map for Qwen4, or the whole edit file for NemoChonk Nano) and `vision/mmproj` (the vision projector) are
  described in [granite-file-changelog.md](granite-file-changelog.md) and in each model's pack section:
  [Qwen4-35B-A3B](models/qwen4exp.md#pack), [NemoChonk Nano 95B A7B](models/mistral5.md),
  [Muse Glimmer 1.5 30B](models/muse_glimmer.md#pack), [Nemotron Cascade 3 30B A3B](models/nemotron_h.md#pack), and
  [Hy4.1-flash](models/hy_v4_flash.md#pack).

## `NVFP4_PLANES` (tensor type 45)

An NVFP4 matrix of `rows` x `K` (rows a multiple of 128, K of 64) as two planes in one tensor, 36 bytes per 64 values like
ggml's NVFP4 blocks (NInfer's and Infernix's `block_scale_k16_m128x4` layout without its FP32 word). The Inkling 2 Mini and
Qwen4-35B-A3B packs store no such tensor; the engine rounds their drafter block products to this layout in memory at load:

- **Codes**, `rows * K / 2` bytes from the tensor's start: row-major, byte `b` of a row holds value `2b` in its low nibble and
  `2b + 1` in its high nibble (E2M1, as NVIDIA's checkpoints store them).
- **Scales**, `rows * K / 16` UE4M3 bytes right after the codes, one per 16 values: 512-byte tiles of 128 rows x 4 groups,
  row-block major, so the scale of row `r` and group `g` (`= k / 16`) sits at
  `((r / 128) * (K / 64) + g / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4`.
- The matrix's FP32 scale is a separate F32 [1] tensor `<name>.scale`; a value is `e2m1 * ue4m3 * scale`.

[nvfp4_planes.hpp](../include/granite/kernels/nvfp4_planes.hpp) is the engine's copy of this layout.

## Inkling 2 Mini pack

The pack (`Inkling-2-Mini-NVFP4-DQ8.granite`, 19.7 GB) comes from Thinking Machines Lab's official release alone
([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0): both safetensors files
(`model` and the DSpark drafter `mtp`), `config.json`, `hf_quant_config.json`, the tokenizer files and the chat template. No other
input. [checkpoint_inkling2.py](../tools/convert/checkpoint_inkling2.py) is what `convert.py --checkpoint` runs on a checkpoint of
model type `inkling2_loop`; the drafter is in the release.

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir Inkling-2-Mini
python3 tools/convert/convert.py --checkpoint Inkling-2-Mini --out Inkling-2-Mini-NVFP4-DQ8.granite --name "Inkling 2 Mini"
```

- `experts` and `experts.layout`: the routed experts of each of the 24 layers, 128 to a layer, one blob per expert in the order
  `[gate | up | down]` (the checkpoint's `w13` rows alternate gate and up; they are separated). `experts.layout` is a text file with
  one `layer gu_type d_type offset blob_bytes` line per layer after a header line.
  - Layers 0 to 19 (the release's NVFP4): NVFP4 (type 40) blobs of 4,478,992 bytes. The E2M1 codes and the E4M3 scale of every 16
    values move bit for bit, the nibbles regrouped into 64-value blocks; the blob ends in an FP32 tail `{s_gate, s_up, s_down, 0}`
    with `s = amax / outer_scale_denominator` of the expert's matrices (gate and up share one `s`, from `w13`).
  - Layers 20 to 23 (the release's MXFP8): Q8_0 blobs of 8,460,288 bytes, no tail. Each value is its E4M3 code times
    2^(UE8M0 - 127) in ggml's reference Q8_0 rounding; one Q8_0 block is one MXFP8 block, so the 36 blocks of a down row and the 72
    of a gate or up row are the release's own. Rounding error 0.54% RMS of the release's values
    ([precision](precision/inkling2.md)).
  - The engine reads a row of an expert 256 values at a time, so it allocates each layer's experts with `mmq::read_past_bytes`
    extra zeroed bytes after the last blob; the file holds none.
- `gguf`: every other text tensor in llama.cpp-style names. The attention projections (q, k, v, relative-bias, gate, sink,
  output) and the k and v short convolutions' weight projections Q8_0 (ggml's reference rounding of the BF16 values); the token embedding and the output head BF16 as stored, their
  padded rows past the real vocabulary (200,058 of 201,024) dropped, the engine rounding the head to Q8_0 as it loads; the loop
  controllers BF16 as stored; norms, the block-residual and message queries, the router and its bias, the short-convolution taps,
  the relative-bias tables and the clip scales F32 (exact). The drafter's tensors are in it as `dspark.*`, BF16 and F32 as stored.
- `vision/mmproj`: the vision tower as llama.cpp's clip GGUF (projector `inkling2v`), BF16 and F32 as stored. A Qwen4 pack
  carries its `qwen3vl_merger` the same way ([Qwen4](models/qwen4exp.md#images)); NemoChonk's encoder is in its own tensors,
  and Muse Glimmer's comes from Meta's projector file through `--mmproj` ([Muse Glimmer](models/muse_glimmer.md#images)).
- `tokenizer/*` and `meta`: the release's tokenizer files and chat template, its geometry (24 layers, the prelude, core and coda
  ranges, the loop's passes, the experts) and its license; the pretokenizer is the checkpoint's o200k split.
- 18.38 GiB: experts 14.71, `gguf` 3.03 (drafter included), vision 0.60. Every rounding is deterministic and runs once, in pieces by
  worker processes. How each tensor rounds and what it costs in quality: [precision](precision/inkling2.md).
