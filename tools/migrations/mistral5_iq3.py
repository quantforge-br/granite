"""Import just the 28 routed IQ3_XXS layers from Magnitude into a migrated Nano pack."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile
from model_file import ModelFile, ModelWriter

IQ_SHA = "66e38e810a858b559d65dbacbfdbf3ac903f961b0a08358b1ea50725de96b31f"
N = 512
HALF = 4096 * 768 // 256 * 98
MX = 4096 * 768 // 32 * 17 * 2


def read_at(f, off, size):
    f.seek(off)
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"short read at {off} in {f.name}")
    return data


def convert(src, gguf, out):
    if out.exists():
        raise FileExistsError(out)
    with gguf.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != IQ_SHA:
            raise ValueError("unexpected Magnitude IQ3_XXS SHA256")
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
    if sorted(orig) != [[i, 39, 39, i * MX * N, MX] for i in range(29)]:
        raise ValueError("unexpected MXFP4 layout")
    ranges = []
    with src.open("rb") as a, gguf.open("rb") as b:
        for i, layer in zip(moe, layers):
            prefix = f"blk.{layer}."
            router = ts[prefix + "ffn_gate_inp.weight"]
            ref = meta["tensors"][f"blk.{i - 1}.moe_router"]
            size = N * 3072 * 2
            if (router.type_id != 30 or router.shape != [3072, N] or ref["bytes"] != size or
                    read_at(b, iq.data_start + router.offset, size) !=
                    read_at(a, pack.section("gguf")[0] + ref["offset"], size)):
                raise ValueError(f"router mismatch at sublayer {i}, GGUF block {layer}")
            pair = []
            for role, shape in [("up", [768, 4096, N]), ("down", [4096, 768, N])]:
                t = ts[prefix + f"ffn_{role}_exps.weight"]
                if t.type_id != 18 or t.shape != shape or t.expected_bytes() != N * HALF:
                    raise ValueError(f"unexpected {t}")
                pair.append(iq.data_start + t.offset)
            ranges.append(pair)

    def chunks():
        with src.open("rb") as a, gguf.open("rb") as b:
            for up, down in ranges:
                for e in range(N):
                    yield read_at(b, up + e * HALF, HALF)
                    yield read_at(b, down + e * HALF, HALF)
            mtp = pack.section("experts")[0] + 28 * MX * N
            for e in range(N):
                yield read_at(a, mtp + e * MX, MX)

    layout = ["# layer gu_type d_type offset blob_bytes"]
    layout += [f"{i} 18 18 {i*N*2*HALF} {2*HALF}" for i in range(28)]
    layout.append(f"28 39 39 {28*N*2*HALF} {MX}")
    meta["routed_experts"] = {"main": "IQ3_XXS", "mtp": "MXFP4", "gguf_sha256": IQ_SHA}
    tmp = out.with_suffix(".partial")
    w = ModelWriter(str(tmp))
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "gguf", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    convert(args.src, args.gguf, args.out)
