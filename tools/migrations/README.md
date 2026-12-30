# Migration

`pack_to_granite.py` turns an upstream Basalt pack (`.basalt`) into a `.granite` pack, which is what the engine reads.
Both are version 2 of one container; granite's has its own names (the magics and `meta`'s `format`). Nothing is downloaded
or re-quantized: every other section is copied byte for byte, each checked against the SHA-256 in the old file's table.

```sh
python3 tools/migrations/pack_to_granite.py Inkling-2-Mini-NVFP4-DQ8.basalt Inkling-2-Mini-NVFP4-DQ8.granite
```

It needs Python 3.10+ (no packages) and free disk space for a second copy of the pack. The old file is only read; delete
it once the new one runs. What changed: [the file format changelog](../../docs/granite-file-changelog.md).

`config_v1_to_v2.py` turns a single-model server config (`"server"` naming the model, `"engine"` its flags) into the v2
shape with `"models"`, which is what the server reads ([configuration](../../docs/configuration/models.md)). The old file
is only read: it prints the new one, or writes it to a new file with `-o`.

```sh
python3 tools/migrations/config_v1_to_v2.py granite_config.json -o granite_config.v2.json
```

`mistral5_mxfp6.py` writes a migrated Nano pack again with the MXFP8 matrices of its blocks and its head rounded to
MXFP6: E2M3 codes under a power-of-two scale per 32 values, in the layout `mx6_mmvq` reads
([kernels.hpp](../../include/granite/models/mistral5/kernels.hpp)). The rounding loses precision once (about 1.2% of the
weights' RMS on the Nano Preview); every other tensor and section is copied, and the old file is only read. It needs
numpy and free disk space for a second copy of the pack.

```sh
python3 tools/migrations/mistral5_mxfp6.py Nano.granite Nano-MXFP6.granite
```

`mistral5_iq3.py` writes a migrated Nano pack again with the routed experts of its 28 MoE layers taken from
ISTA-DASLab's GSQ-RCO IQ3_S GGUF of the model, the one file it accepts (checked by its SHA-256). Every router of the GGUF must match the
pack's values exactly (each BF16 value equals its F32 counterpart), which proves the layer and expert order; the MTP layer's experts stay MXFP4, and every other
section is copied and checked against the SHA-256 in the old file's table. It needs Python 3.11+ (no packages) and free
disk space for a second copy of the pack.

```sh
python3 tools/migrations/mistral5_iq3.py Nano.granite Nano-IQ3_S.gguf Nano-IQ3_S.granite
```
