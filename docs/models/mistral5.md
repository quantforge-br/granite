# NemoChonk Nano 95B A7B

Granite's `mistral5` path runs the NemoChonk Nano 95B A7B hybrid Mistral 5 pack in tensor parallel over two sm_86 cards. The supported local pack keeps routed experts in IQ3_XXS and the trunk in MXFP6.

## Running the pack

Use one session, two peer cards and an explicit KV format.

```sh
bin/granite --serve \
  --model /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  --gpu 1,0 --expert-mode tp --kv fp8 --spec 0 --max-context 262144
```

`--expert-mode peer` keeps whole experts on cards. `tp` splits each expert across the pair. The default Mistral 5 path requires two cards, one session and `--spec 0`.

## Residual refusal edit

The optional `--edit` flag loads an OpenUncensored safetensors residual edit. It does not rewrite the `.granite` file or the IQ3_XXS expert bytes. The edit is applied after each block's dense residual writer and is copied to both cards. `--edit-strength` accepts one value or three comma-separated values for the rank-3 basis.

```sh
bin/granite --serve \
  --model /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  --edit /models/OpenUncensored/abliteration_edit.safetensors \
  --edit-strength 1.0 \
  --gpu 1,0 --expert-mode tp --kv fp8 --spec 0 --max-context 262144
```

The edit loader accepts the rank-3, width-3072, block-8-to-35 file format. It verifies finite values and orthonormal bases before allocating the edit. Strength zero leaves all edit pointers disabled, which is the force-zero control. Strength values are limited to `[0, 2]`.

The external edit is intentional. It keeps the source pack reusable and makes rollback a profile or command-line change. Record the edit hash with the pack hash in the experiment provenance.

## Validation

Start with the short smoke test from the `local-abliteration` skill. Compare the base, force-zero, `0.75`, `1.0` and `1.15` variants with `--spec 0`, temperature zero and the same prompt set. Run the full quality and capability evaluation only after selecting a candidate. The current pack has no BF16 quality reference in this backend, so report paired task deltas and benign-prompt KL separately.

The repository includes a wrapper for the fixed Granite fixtures:

```sh
tools/nemochonk_edit_smoke.sh \
  /models/NemoChonk-Nano-95B-A7B-IQ3_XXS-MXFP6-Granite/model.granite \
  /models/OpenUncensored/abliteration_edit.safetensors \
  /tmp/nemochonk-edit-smoke 1,0
```

It starts a fresh process for each variant and stores JSON reports and engine logs. The wrapper uses the current binary, `--spec 0`, seed 42, the `conv`, `struct` and `prose` fixtures, and one 16k prefill. It does not promote a candidate or modify a profile.
