"""Import just the 28 routed layers of ISTA-DASLab's GSQ-RCO IQ3_S GGUF into a Nano pack, their blocks unchanged."""
import argparse
import array
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile
from model_file import ModelFile, ModelWriter

IQ_SHA = "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409"
N = 512
BLOCKS = 4096 * 768 // 256          # of an expert's up rows, and of its down rows
BLOCK_BYTES = {16: 66, 18: 98, 21: 110, 22: 82}         # IQ2_XXS, IQ3_XXS, IQ3_S, IQ2_S
UP_TYPES, DOWN_TYPES = (16, 18, 21), (18, 21, 22)       # what the engine's kernels read
MX = 4096 * 768 // 32 * 17 * 2


def read_at(f, off, size):
    f.seek(off)
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"short read at {off} in {f.name}")
    return data


def same_router(bf16, f32):
    """The FP32 rows hold exactly the BF16 rows' values."""
    a, b = array.array("H", bf16), array.array("H", f32)
    return len(b) == 2 * len(a) and not any(b[::2]) and b[1::2] == a


def convert(src, gguf, out):
    if out.exists():
        raise FileExistsError(out)
    with gguf.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != IQ_SHA:
            raise ValueError("unexpected GSQ-RCO IQ3_S SHA256")
    pack, iq = ModelFile(str(src)), GGUFFile(gguf)
    for key in pack.names():
        if not pack.verify(key):
            raise ValueError(f"invalid hash for {key}")
    meta = json.loads(pack.read("meta"))
    pattern = meta["gguf_kv"]["mistral5.layer_pattern"]
    # The GGUF folds a dense MLP into the preceding mixer. Check every
    # router row against the original to certify layer and expert order.
    moe = [i for i, c in enumerate(pattern) if c == "E"]
    layers = [sum(c in "M*" for c in pattern[:i]) - 1 for i in moe]
    if meta["arch"] != "mistral5" or len(layers) != 28 or len(set(layers)) != 28:
        raise ValueError("unexpected MoE geometry")
    ts = {t.name: t for t in iq.tensors}
    orig = [list(map(int, l.split())) for l in pack.read("experts.layout").decode().splitlines()
            if l and not l.startswith("#")]
    mtp = [l for l in orig if l[0] == 28]
    if len(orig) != 29 or len(mtp) != 1 or mtp[0][1:3] != [39, 39] or mtp[0][4] != MX:
        raise ValueError("unexpected experts layout")
    ranges, layout, at = [], ["# layer gu_type d_type offset blob_bytes"], 0
    with src.open("rb") as a, gguf.open("rb") as b:
        for n, (i, layer) in enumerate(zip(moe, layers)):
            prefix = f"blk.{layer}."
            router = ts[prefix + "ffn_gate_inp.weight"]
            ref = meta["tensors"][f"blk.{i - 1}.moe_router"]
            size = N * 3072 * 2
            if (router.type_id != 0 or router.shape != [3072, N] or ref["bytes"] != size or
                    not same_router(read_at(a, pack.section("gguf")[0] + ref["offset"], size),
                                    read_at(b, iq.data_start + router.offset, 2 * size))):
                raise ValueError(f"router mismatch at sublayer {i}, GGUF block {layer}")
            pair = []
            for role, shape, types in [("up", [768, 4096, N], UP_TYPES), ("down", [4096, 768, N], DOWN_TYPES)]:
                t = ts[prefix + f"ffn_{role}_exps.weight"]
                if t.type_id not in types or t.shape != shape or t.expected_bytes() != N * BLOCKS * BLOCK_BYTES[t.type_id]:
                    raise ValueError(f"unexpected {t}")
                pair.append((iq.data_start + t.offset, BLOCKS * BLOCK_BYTES[t.type_id], t.type_id))
            ranges.append(pair)
            blob = pair[0][1] + pair[1][1]
            layout.append(f"{n} {pair[0][2]} {pair[1][2]} {at} {blob}")
            at += N * blob
    layout.append(f"28 39 39 {at} {MX}")

    def chunks():
        with src.open("rb") as a, gguf.open("rb") as b:
            for pair in ranges:
                for e in range(N):
                    for off, size, _ in pair:
                        yield read_at(b, off + e * size, size)
            first = pack.section("experts")[0] + mtp[0][3]
            for e in range(N):
                yield read_at(a, first + e * MX, MX)

    meta["routed_experts"] = {"main": "GSQ-RCO IQ3_S", "mtp": "MXFP4", "gguf_sha256": IQ_SHA}
    tmp = Path(str(out) + ".partial")
    w = ModelWriter(str(tmp))
    try:
        for key in pack.names():
            if key == "meta":
                w.add_bytes(key, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
            elif key == "experts.layout":
                w.add_bytes(key, ("\n".join(layout) + "\n").encode())
            elif key == "experts":
                w.add_chunks(key, chunks())
            else:
                w.add_file(key, str(src), *pack.section(key))
        w.close()
        check = ModelFile(str(tmp))
        for key in pack.names():
            if not check.verify(key):
                raise ValueError(f"bad hash after writing {key}")
        tmp.rename(out)
    except BaseException:                       # no partial file is left behind
        tmp.unlink(missing_ok=True)             # before the close, which fails again on a full disk
        w.f.close()
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "gguf", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    convert(args.src, args.gguf, args.out)
