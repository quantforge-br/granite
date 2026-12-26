#!/usr/bin/env python3
"""Fails when AVX-512 code can run on a host that has no AVX-512.

Two things run without a CPU check: any object that is not a dedicated AVX-512 kernel file, and the
static initializers of every object (they run before main). So the check fails on an AVX-512
instruction (EVEX prefix) in either of those. Usage: check_isa_isolation.py BUILD_DIR [--list]
"""
import pathlib
import re
import shutil
import subprocess
import sys

# The ends of the paths of the objects built with AVX-512 flags on purpose; their kernels are reached through a run-time
# CPU check.
AVX512_OBJECTS = ("src/kernels/cpu/iq_avx512.cpp.o", "src/kernels/cpu/nvfp4_avx512.cpp.o", "src/kernels/cpu/expert.cpp.o",
                  "ggml_dots_avx512.dir/src/kernels/cpu/ggml/ggml_cpu_dots.c.o", "src/vision/gemm_cpu_avx512.cpp.o")
# EVEX-encoded instructions start with byte 0x62 in 64-bit mode, whatever registers they name.
# A long instruction wraps onto continuation lines that carry no mnemonic, so the mnemonic is required.
EVEX = re.compile(r"^\s*[0-9a-f]+:[\t ]+62 [0-9a-f ]*\t\s*[a-z]")
STATIC_INIT = re.compile(r"^\?\?__E|^_GLOBAL__sub_I_|^__cxx_global_var_init|^_GLOBAL__I_")


def disassembler():
    for name in ("llvm-objdump", "objdump"):
        path = shutil.which(name)
        if path:
            return path
    return sys.exit("no objdump found")


def scan(tool, obj):
    run = subprocess.run([tool, "-d", "-r", str(obj)], capture_output=True, text=True, check=False)
    if run.returncode:
        sys.exit(f"{obj}: {run.stderr.strip()}")
    sym = None
    found = {}
    for line in run.stdout.splitlines():
        m = re.match(r"[0-9a-f]+ <(.+)>:", line)
        if m:
            sym = m.group(1)
        elif sym and EVEX.match(line):
            found.setdefault(sym, [0, line.strip()])[0] += 1
    return found


def main():
    build = pathlib.Path(sys.argv[1])
    listing = "--list" in sys.argv
    tool = disassembler()
    objects = sorted(build.rglob("*.o"))
    if not objects:
        sys.exit(f"no object files under {build}")
    bad = 0
    for obj in objects:
        dedicated = obj.as_posix().endswith(AVX512_OBJECTS)
        for sym, (n, first) in scan(tool, obj).items():
            wrong = not dedicated or bool(STATIC_INIT.match(sym))
            if wrong or listing:
                print(f"{'WRONG' if wrong else 'kernel'} {obj.name} {sym} ({n}) e.g. {first}")
            bad += wrong
    print(f"{bad} function(s) outside the dispatched kernels use AVX-512")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
