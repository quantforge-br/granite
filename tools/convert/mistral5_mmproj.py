"""A Mistral 5 pack's Pixtral encoder (its v.* tensors) as llama.cpp's projector GGUF (architecture clip, projector pixtral):
the file the engine's --mmproj and llama.cpp's mtmd read.

    python3 tools/convert/mistral5_mmproj.py PACK.granite OUT.gguf

Names, metadata and tensor types are those llama.cpp's `convert_hf_to_gguf.py --mistral-format --mmproj --outtype bf16`
writes for the release (conversion/pixtral.py): the matrices BF16 as stored, the fused q|k|v and gate|up split into
attn_q, attn_k, attn_v and ffn_gate, ffn_up, the patch embedding and the patch merger F32 (the type llama.cpp forces on
them), the norms F32, and the token embedding's [IMG_BREAK] row as v.token_embd.img_break (F32). q and k keep the
release's row order, the interleaved rotary pairs: llama.cpp permutes the rows of Hugging Face checkpoints back to that
order and leaves the release's as they are."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

# mistral_common's DATASET_MEAN and DATASET_STD, what llama.cpp writes for a Mistral-format checkpoint
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
FILE_TYPE_BF16 = 32   # llama.cpp's LlamaFileType.MOSTLY_BF16


def widen(bf16: bytes) -> bytes:
    """BF16 words as the F32 values they are (exact)."""
    return (np.frombuffer(bf16, "<u2").astype("<u4") << 16).tobytes()


def convert(pack, out):
    pack, out = Path(pack), Path(out)
    if out.exists():
        raise FileExistsError(out)
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "mistral5":
        raise ValueError(f"{pack}: not a mistral5 pack")
    kv = meta["gguf_kv"]
    if "mistral5.vision.block_count" not in kv:
        raise ValueError(f"{pack}: the pack carries no image encoder (mistral5.vision.*)")

    def v(key):
        return kv["mistral5.vision." + key]

    W, F, L, P = int(v("embedding_length")), int(v("feed_forward_length")), int(v("block_count")), int(v("patch_size"))
    E, brk = int(kv["mistral5.embedding_length"]), int(v("image_break_token_id"))
    # llama.cpp writes the release's norm_eps (params.json) as the tower's epsilon
    eps = float((meta.get("params") or {}).get("norm_eps", kv["mistral5.attention.layer_norm_rms_epsilon"]))
    base, _ = m.section("gguf")
    tensors = meta["tensors"]
    w = GGUFWriter()
    for key, value, kind in (
            ("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
            ("general.name", str(meta.get("name") or "mistral5"), "string"), ("general.file_type", FILE_TYPE_BF16, "u32"),
            ("general.quantization_version", 2, "u32"),
            ("clip.has_vision_encoder", True, "bool"), ("clip.vision.projection_dim", E, "u32"),
            ("clip.vision.image_size", int(v("image_size")), "u32"), ("clip.vision.patch_size", P, "u32"),
            ("clip.vision.embedding_length", W, "u32"), ("clip.vision.feed_forward_length", F, "u32"),
            ("clip.vision.block_count", L, "u32"), ("clip.vision.attention.head_count", int(v("head_count")), "u32"),
            ("clip.vision.image_mean", MEAN, "array:f32"), ("clip.vision.image_std", STD, "array:f32"),
            ("clip.projector_type", "pixtral", "string"), ("clip.vision.attention.layer_norm_epsilon", eps, "f32"),
            ("clip.rope.freq_base", float(v("rope.freq_base")), "f32"), ("clip.use_silu", True, "bool"),
            ("clip.vision.preproc_image_size", int(v("image_size")), "u32"),
            ("clip.vision.image_resize_algo", "bicubic_opencv", "string"),
            ("clip.vision.spatial_merge_size", int(v("spatial_merge_size")), "u32")):
        w.add(key, value, kind)

    with pack.open("rb") as f:
        def raw(name, kind, shape, at=0, size=None):
            t = tensors.get(name)
            if not t or t["type"] != kind or t["shape"] != shape:
                raise ValueError(f"{pack}: {name} is missing or not {kind} {shape}")
            size = t["bytes"] - at if size is None else size
            f.seek(base + t["offset"] + at)
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f"{pack}: {name} is cut short")
            return data

        w.add_raw("v.patch_embd.weight", [P, P, 3, W], "F32", widen(raw("v.patch_embd", "BF16", [P, P, 3, W])))
        w.add_raw("v.pre_ln.weight", [W], "F32", raw("v.ln_pre", "F32", [W]))
        sq, sf = W * W * 2, F * W * 2
        for i in range(L):
            b = f"v.blk.{i}."
            qkv = raw(b + "attn_qkv", "BF16", [W, 3 * W])
            gu = raw(b + "ffn_gate_up", "BF16", [W, 2 * F])
            for name, shape, data in (("attn_q", [W, W], qkv[:sq]), ("attn_k", [W, W], qkv[sq:2 * sq]),
                                      ("attn_v", [W, W], qkv[2 * sq:]),
                                      ("attn_out", [W, W], raw(b + "attn_out", "BF16", [W, W])),
                                      ("ffn_gate", [W, F], gu[:sf]), ("ffn_up", [W, F], gu[sf:]),
                                      ("ffn_down", [F, W], raw(b + "ffn_down", "BF16", [F, W]))):
                w.add_raw(b + name + ".weight", shape, "BF16", data)
            w.add_raw(b + "ln1.weight", [W], "F32", raw(b + "attn_norm", "F32", [W]))
            w.add_raw(b + "ln2.weight", [W], "F32", raw(b + "ffn_norm", "F32", [W]))
        w.add_raw("mm.input_norm.weight", [W], "F32", raw("v.pre_proj_norm", "F32", [W]))
        w.add_raw("mm.patch_merger.weight", [4 * W, W], "F32", widen(raw("v.merger", "BF16", [4 * W, W])))
        w.add_raw("mm.1.weight", [W, E], "BF16", raw("v.adapter_in", "BF16", [W, E]))
        w.add_raw("mm.2.weight", [E, E], "BF16", raw("v.adapter_out", "BF16", [E, E]))
        vocab = tensors["token_embd"]["shape"][1]
        if not 0 <= brk < vocab:
            raise ValueError(f"{pack}: [IMG_BREAK] id {brk} outside the vocabulary")
        w.add_raw("v.token_embd.img_break", [E], "F32", widen(raw("token_embd", "BF16", [E, vocab], brk * E * 2, E * 2)))
    tmp = out.with_name(out.name + ".partial")
    w.write(tmp)
    tmp.rename(out)
    return len(w.tensors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pack", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    n = convert(a.pack, a.out)
    print(f"{n} tensors, {a.out.stat().st_size >> 20} MiB")
