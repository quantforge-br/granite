"""Build the single .granite model file from a safetensors checkpoint.

    python3 tools/convert/convert.py --checkpoint DIR --out MODEL.granite [--name NAME] [--workers N] [--force]

From Thinking Machines' Inkling 2 Mini release (tools/convert/checkpoint_inkling2.py)
  --checkpoint DIR   a checkpoint of model type inkling2_loop: the release's safetensors (the model and its DSpark
                     drafter), config.json, hf_quant_config.json, the tokenizer files and the chat template. Everything
                     comes from DIR

From Meta's Muse Glimmer 1.5 INT4 release (tools/convert/checkpoint_muse_glimmer.py)
  --checkpoint DIR   a checkpoint of model type muse_glimmer: the release's packed safetensors, config.json,
                     qat_quantization_spec.json, the tokenizer files and the chat template

  --drafter DIR      the release's DFlash 2 assistant (config.json and model.safetensors), carried in the same pack
  --gguf FILE        take the weights from this GGUF of the same model, a type a tensor, block for block
                     (tools/convert/gguf_muse_glimmer.py); --checkpoint gives the settings and the tokenizer
  --imatrix FILE     with --gguf: an importance matrix of the model (GGUF), which names the columns of the products'
                     inputs that a prompt takes apart

From NVIDIA's Nemotron Cascade 3 30B A3B with 5-bit experts (tools/convert/checkpoint_nemotron_h.py)
  --checkpoint DIR   the release's config.json (model type nemotron_h), generation_config.json, tokenizer files and chat
                     template; no weights are read from it
  --trunk FILE       a BF16 GGUF of the model, the first part when it is split: everything but the routed experts
  --gguf FILE        a GGUF of the same model with Q5_0 / Q5_1 routed experts, which are taken block for block
  --sums FILE        sha256sum's list of those files, which each of them has to match

From Tencent's Hy4.1-flash in a GGUF with a type a tensor (tools/convert/checkpoint_hy_v4_flash.py)
  --checkpoint DIR   the release's config.json (model type hy_v4_flash), tokenizer.json and chat template, which the GGUF has to
                     agree with; no weights are read from it
  --gguf FILE        the model, its blocks taken as they are. The n-gram table stays a file of its own
  --drafter FILE     the release's DFly2 drafter, the BF16 GGUF, carried in the same pack
  --mmproj FILE      the model's vision projector (GGUF), carried whole
  --sums FILE        sha256sum's list of those files, which each of them has to match

Options
  --name NAME        the model's name, reported by the server
  --workers N        converter processes
  --force            overwrite --out

It writes a version 2 file. Sections are listed in include/granite/core/model_format.hpp. Everything is streamed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file
from model_file import ModelWriter  # noqa: E402

FINGERPRINT_BYTES = 64 << 20


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


# ------------------------------------------------------------------ helpers
def fingerprint(path: Path) -> str:
    """sha256 over the first and last 64 MiB and the size: fast, and enough to tell two files apart."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


# ------------------------------------------------------------------ the conversion
class Job:
    def __init__(self, writer: ModelWriter):
        self.w = writer
        self.rows: list[tuple[str, int]] = []
        self.t0 = time.time()

    def _report(self, name, nbytes, secs):
        mbs = nbytes / (1 << 20) / secs if secs > 0 else float("inf")
        print(f"  {name:<44} {nbytes / (1 << 30):9.3f} GiB {mbs:9.0f} MB/s", flush=True)
        self.rows.append((name, nbytes))

    def bytes(self, name, data: bytes):
        t = time.time()
        self.w.add_bytes(name, data)
        self._report(name, len(data), time.time() - t)

    def file(self, name, src, offset=0, size=None):
        t = time.time()
        self.w.add_file(name, str(src), offset, size)
        self._report(name, self.w.entries[-1][2], time.time() - t)

    def chunks(self, name, chunks):
        t = time.time()
        n = self.w.add_chunks(name, chunks)
        self._report(name, n, time.time() - t)


def checkpoint_model_type(d: Path) -> str | None:
    """The `model_type` of a checkpoint directory's config.json (None when it has none)."""
    cfg = d / "config.json"
    if not cfg.is_file():
        return None
    return json.loads(cfg.read_text(encoding="utf-8")).get("model_type")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="the .granite file to write")
    ap.add_argument("--name")
    ap.add_argument("--checkpoint", metavar="DIR", help="a checkpoint (inkling2_loop, muse_glimmer, nemotron_h or hy_v4_flash): a whole pack")
    ap.add_argument("--drafter", metavar="PATH", help="a drafter to carry in the pack: a DFlash 2 checkpoint's directory (muse_glimmer) or a DFly2 BF16 GGUF (hy_v4_flash)")
    ap.add_argument("--gguf", metavar="FILE", help="a GGUF of the same model to take the weights from (muse_glimmer, hy_v4_flash), or the routed experts (nemotron_h)")
    ap.add_argument("--trunk", metavar="FILE", help="a BF16 GGUF with everything but the routed experts (nemotron_h)")
    ap.add_argument("--mmproj", metavar="FILE", help="a vision projector's GGUF to carry in the pack (hy_v4_flash)")
    ap.add_argument("--sums", metavar="FILE", help="sha256sum's list of the source files (nemotron_h, hy_v4_flash)")
    ap.add_argument("--imatrix", metavar="FILE", help="with --gguf: the model's importance matrix (muse_glimmer)")
    ap.add_argument("--workers", type=int, default=16, help="converter processes (inkling2_loop)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()
    if not a.out:
        ap.error("--out is required")
    if not a.checkpoint:
        ap.error("--checkpoint is required")
    if not Path(a.checkpoint).is_dir():
        ap.error(f"missing input: {a.checkpoint}")
    model_type = checkpoint_model_type(Path(a.checkpoint))
    if a.drafter and not (Path(a.drafter).is_dir() if model_type == "muse_glimmer" else model_type == "hy_v4_flash" and Path(a.drafter).is_file()):
        ap.error("--drafter takes a drafter's directory with a muse_glimmer checkpoint, its GGUF file with a hy_v4_flash one")
    if a.gguf and (model_type not in ("muse_glimmer", "nemotron_h", "hy_v4_flash") or not Path(a.gguf).is_file()):
        ap.error("--gguf takes a GGUF file, with a muse_glimmer, a nemotron_h or a hy_v4_flash checkpoint")
    if a.mmproj and (model_type != "hy_v4_flash" or not Path(a.mmproj).is_file()):
        ap.error("--mmproj takes a projector's GGUF file, with a hy_v4_flash checkpoint")
    if a.imatrix and not (a.gguf and model_type == "muse_glimmer" and Path(a.imatrix).is_file()):
        ap.error("--imatrix takes an importance matrix's file, with --gguf and a muse_glimmer checkpoint")
    if model_type == "nemotron_h":
        if not a.gguf or not a.trunk:
            ap.error("a nemotron_h checkpoint takes --trunk, its BF16 GGUF, and --gguf, the one with the experts")
        import checkpoint_nemotron_h as N
        N.build(a, Job, die)
        return
    if a.trunk:
        ap.error("--trunk goes with a nemotron_h checkpoint")
    if model_type == "hy_v4_flash":
        if not a.gguf:
            ap.error("a hy_v4_flash checkpoint takes --gguf, the file with its weights")
        import checkpoint_hy_v4_flash as H
        H.build(a, Job, die)
        return
    if a.sums:
        ap.error("--sums goes with a nemotron_h or a hy_v4_flash checkpoint")
    if model_type == "muse_glimmer":
        import checkpoint_muse_glimmer as M
        M.build(a, Job, fingerprint, die)
        return
    if model_type != "inkling2_loop":
        ap.error(f"{a.checkpoint}: model type {model_type!r}; --checkpoint takes an Inkling 2 (inkling2_loop), a Muse Glimmer "
                 "(muse_glimmer), a Nemotron Cascade 3 (nemotron_h) or a Hy4.1-flash (hy_v4_flash) checkpoint")
    import checkpoint_inkling2 as I
    I.build(a, Job, fingerprint, die)


if __name__ == "__main__":
    main()
