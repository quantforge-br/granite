"""Add the vision tower to a Muse Glimmer 1.5 pack written before the converter carried it: every section copied byte
for byte (checked against the old file's SHA-256 table), plus `vision/mmproj` made from the release the pack was
built from, as tools/convert/checkpoint_muse_glimmer.py writes it."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "convert"))
import checkpoint as C  # noqa: E402
import checkpoint_muse_glimmer as M  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

SECTION = "vision/mmproj"
NO_HASH = b"\0" * 32


def convert(src: Path, release: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    pack = ModelFile(str(src))
    names = pack.names()
    if "meta" not in names:
        raise ValueError(f"{src}: no meta section")
    meta = json.loads(pack.read("meta"))
    if meta.get("arch") != M.ARCH:
        raise ValueError(f"{src}: a {meta.get('arch')} pack, not {M.ARCH}")
    if SECTION in names:
        raise ValueError(f"{src} already has {SECTION}")
    try:
        ck = C.Checkpoint(release)
        vision = M.Vision(ck)
    except S.ConvertError as e:
        raise ValueError(str(e)) from None
    if hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest() != meta.get("checkpoint", {}).get("config_sha256"):
        raise ValueError(f"{release}/config.json is not the one {src} was built from")
    sizes = {p.name: p.stat().st_size for p in ck.shards}
    for s in meta.get("sources", []):
        if s["path"].startswith("model-") and sizes.get(s["path"]) != s["size"]:
            raise ValueError(f"{release}/{s['path']} is not the shard {src} was built from")
    hashed = [k for k in names if pack.sections[k][2] != NO_HASH]
    for key in hashed:
        if not pack.verify(key):
            raise ValueError(f"invalid hash for {key}")
    tmp = out.with_name(out.name + ".partial")
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as d:
            mp = Path(d) / "mmproj.gguf"
            vision.write(mp, meta["name"], meta.get("gguf_kv", {}).get("general.license", ""))
            w = ModelWriter(str(tmp))
            for key in names:
                if key == "meta":
                    w.add_file(SECTION, str(mp))
                w.add_file(key, str(src), *pack.section(key))
            w.close()
        check = ModelFile(str(tmp))
        for key in hashed:
            if check.sections[key][2] != pack.sections[key][2] or not check.verify(key):
                raise ValueError(f"bad hash after writing {key}")
        if not check.verify(SECTION):
            raise ValueError(f"bad hash after writing {SECTION}")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path, help="the Muse Glimmer 1.5 .granite pack")
    p.add_argument("release", type=Path, help="the release directory it was built from")
    p.add_argument("out", type=Path, help="the new .granite pack")
    args = p.parse_args()
    convert(args.pack, args.release, args.out)
