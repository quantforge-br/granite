"""Round the MXFP8 blocks and head of a migrated Nano pack to MXFP6: E2M3 codes under a power-of-two scale per 32 values."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter, Stream

TYPE_ID = 1002                                 # kMxfp6Type (include/granite/models/mistral5/kernels.hpp)
HOW = "MXFP8 rounded once to E2M3 under a power-of-two scale per 32 values, of two scales the one of the lower squared error"
BLOCKS = 1 << 18                               # blocks of 128 values a pass
E4M3 = np.array([m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7) for e in range(16) for m in range(8)],
                np.float32)
E2M3 = np.array([m / 8 if e == 0 else (1 + m / 8) * 2.0 ** (e - 1) for e in range(4) for m in range(8)], np.float32)
EDGES = (E2M3[1:] + E2M3[:-1]) / 2
TOP = float(E2M3[-1])


def rounds(name):
    return name == "output" or name.startswith("blk.")


def mxfp6_bytes(mxfp8_bytes):
    return mxfp8_bytes // 132 * 100


def pack_groups(codes):
    """[n][32] six-bit codes as [n][24] bytes: four little-endian words, then four halves; word t and half t hold, from
    the low bits, the codes of values 4 t to 4 t + 3 and 16 + 4 t to 19 + 4 t."""
    c = codes.reshape(-1, 2, 4, 4).transpose(0, 2, 1, 3).reshape(-1, 4, 8).astype(np.uint64)
    bits = np.zeros(c.shape[:2], np.uint64)
    for j in range(8):
        bits |= c[:, :, j] << np.uint64(6 * j)
    out = np.empty((len(c), 24), np.uint8)
    out[:, :16] = (bits & np.uint64(0xFFFFFFFF)).astype("<u4").view(np.uint8).reshape(-1, 16)
    out[:, 16:] = (bits >> np.uint64(32)).astype("<u2").view(np.uint8).reshape(-1, 8)
    return out


def round_blocks(raw):
    """Whole MXFP8 blocks (132 bytes: 4 UE8M0 scales, then 128 E4M3 codes) as MXFP6 blocks (100 bytes: 4 scales, then a
    group of 32 codes for each), with the squared error and the squared values."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, 132)
    scales = b[:, :4].astype(np.int32)
    codes = b[:, 4:].reshape(-1, 4, 32)
    if np.any((codes & 127) == 127):
        raise ValueError("NaN code")
    mag = np.ldexp(E4M3[codes & 127], (scales - 127)[:, :, None])
    top = mag.max(axis=2)
    live = top > 0
    first = np.ceil(np.log2(np.where(live, top, 1) / TOP)).astype(np.int32)
    best = None
    for s in (first, first - 1):
        a = np.ldexp(mag, -s[:, :, None])
        idx = np.searchsorted(EDGES, np.minimum(a, TOP))
        err = ((E2M3[idx] - a) ** 2).sum(axis=2) * np.ldexp(1.0, 2 * s)
        if best is None:
            best = [idx, s, err]
        else:
            take = err < best[2]
            best[0][take], best[1][take], best[2][take] = idx[take], s[take], err[take]
    idx, s, err = best
    scale = np.where(live, 127 + s, 127)
    if np.any((scales[live] < 10) | (scales[live] > 240)) or scale.min() < 10 or scale.max() > 240:
        raise ValueError("scale out of range")
    six = (idx | np.where((codes & 128) != 0, 32, 0) * (idx != 0)).astype(np.uint8)
    out = np.empty((len(b), 100), np.uint8)
    out[:, :4] = scale
    out[:, 4:] = pack_groups(six.reshape(-1, 32)).reshape(-1, 96)
    return out.tobytes(), float(err.sum()), float((mag.astype(np.float64) ** 2).sum())


def read_at(f, off, size):
    f.seek(off)
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"short read at {off} in {f.name}")
    return data


def convert(src, out):
    if out.exists():
        raise FileExistsError(out)
    pack = ModelFile(str(src))
    for key in pack.names():
        if not pack.verify(key):
            raise ValueError(f"invalid hash for {key}")
    meta = json.loads(pack.read("meta"))
    tensors = meta.get("tensors", {})
    names = sorted(tensors, key=lambda n: tensors[n]["offset"])
    hit = [n for n in names if tensors[n]["type"] == "MXFP8" and rounds(n)]
    if meta.get("arch") != "mistral5" or not hit or any(tensors[n]["bytes"] % 132 for n in hit):
        raise ValueError("no MXFP8 blocks to round")
    base = pack.section("gguf")[0]
    total = [0.0, 0.0]

    def rounded(t):
        with src.open("rb") as f:
            for off in range(0, t["bytes"], 132 * BLOCKS):
                raw, err, power = round_blocks(read_at(f, base + t["offset"] + off, min(132 * BLOCKS, t["bytes"] - off)))
                total[0] += err
                total[1] += power
                yield raw

    parts, at = [], 0
    for n in names:
        t = dict(tensors[n])
        if n in hit:
            parts.append(Stream(mxfp6_bytes(t["bytes"]), rounded(tensors[n])))
            t.update(type="MXFP6", type_id=TYPE_ID, bytes=mxfp6_bytes(t["bytes"]), how="mxfp6")
        else:
            parts.append((str(src), base + t["offset"], t["bytes"]))
        at = (at + TENSOR_ALIGN - 1) // TENSOR_ALIGN * TENSOR_ALIGN
        t["offset"] = at
        at += t["bytes"]
        tensors[n] = t
    meta.setdefault("checkpoint", {})["mxfp6"] = HOW
    tmp = Path(str(out) + ".partial")
    w = ModelWriter(str(tmp))
    try:
        for key in pack.names():
            if key == "meta":
                w.add_bytes(key, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
            elif key == "gguf":
                if w.add_parts(key, parts) != [tensors[n]["offset"] for n in names]:
                    raise ValueError("tensor offsets")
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
    return len(hit), (total[0] / total[1]) ** 0.5 if total[1] else 0.0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    count, error = convert(args.src, args.out)
    print(f"{count} tensors to MXFP6, relative RMS error {100 * error:.2f}%")
