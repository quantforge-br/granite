#!/usr/bin/env python3
"""Layering of the models, what grep cannot see: CMake targets and the names and token ids shared code may not hold."""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = tuple(re.search(r"^set\(GRANITE_BUILTIN_MODELS\s+([^)]*)\)", (ROOT / "cmake/models.cmake").read_text(encoding="utf-8"),
                         re.M).group(1).split())
NAMES = re.compile(r"qwen4exp|mistral5|muse_glimmer|deepseek41|hy4flash|inkling2|Inkling|Hy4-flash|Flash-Next|DeepSeek|Qwen3\.8"
                   r"|Mistral 5|NemoChonk|Muse Glimmer|\b(248044|248045|248046|248056|248058|248059|248320)\b")
status = 0


def fail(title, items):
    global status
    if items:
        status = 1
        print("model layering: " + title + ":", file=sys.stderr)
        for i in items:
            print("  " + i, file=sys.stderr)


def statements(text, verb):
    for m in re.finditer(r"\b" + verb + r"\(([^)]*)\)", re.sub(r"#[^\n]*", "", text)):
        words = m.group(1).split()
        if words:
            yield words[0], words[1:]


files = [ROOT / "CMakeLists.txt"] + sorted(ROOT.glob("src/models/*/**/*.cmake")) + sorted(ROOT.glob("src/models/*/*.cmake"))
text = "\n".join(f.read_text(encoding="utf-8") for f in dict.fromkeys(files))


def owner(target):
    """The model a target belongs to; None when it is shared."""
    for m in MODELS:
        if target.startswith(("model_" + m, m)):
            return m
    return None


def is_test(target, sources):
    return any("tests/" in s for s in sources) or target.endswith(("_test", "_parity", "_bench")) or "${" in target


def own_tool(sources):
    """Every source in one model's folder: the target is that model's."""
    return bool(sources) and all(s.startswith("src/models/") for s in sources if s.startswith("src/"))


targets = {}
for verb in ("add_library", "add_executable"):
    for name, sources in statements(text, verb):
        targets[name] = sources

for name, sources in targets.items():
    if name == "models" or owner(name) or is_test(name, sources) or own_tool(sources):
        continue
    fail("shared target " + name + " builds a model's sources", [s for s in sources if s.startswith("src/models/")])

for name, words in statements(text, "target_link_libraries"):
    who = owner(name)
    if name not in targets or is_test(name, targets[name]) or name == "models" or name.startswith("granite"):
        continue
    bad = [w for w in words if owner(w) and owner(w) != who]
    fail("target " + name + " links another model's library", bad)

tracked = subprocess.check_output(["git", "ls-files", "src", "include"], cwd=ROOT, text=True).split()
hits = []
for f in tracked:
    if f.startswith(("src/models/", "include/granite/models/")) or not f.endswith((".cpp", ".hpp", ".cu", ".cuh", ".h", ".inc")):
        continue
    for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if NAMES.search(line):
            hits.append(f"{f}:{n}: {line.strip()[:100]}")
fail("shared code names a model or its token ids", hits)

# A model's widths in shared code: what a name check cannot see. Each allowed file says why.
WIDTHS = re.compile(r"\b(2560|10240|1382400|1,382,400|3072|6656|19968)\b|\bFF = 640\b|\b48 ?[x*] ?512\b")
WIDTH_OK = {
    "include/granite/program/options.hpp": "2560 MiB, a RAM floor",
    "src/program/cli/help.cpp": "2560 MiB, a RAM floor",
    "src/kernels/cuda/gu2.cuh": "a shared kernel's instance for this width; other widths take the other path",
    "src/prefill/moe_mmq.cu": "the Q2_0 blob layout of that format's instance",
    "include/granite/prefill/moe_mmq.hpp": "the Q2_0 blob layout of that format's instance",
    "include/granite/kernels/cpu/expert.hpp": "the capacity of the Q8_1 activation block, not a model width",
    "include/granite/kernels/cpu/native_expert.hpp": "3072 bytes of a quantized activation, not a model width",
    "include/granite/kernels/router.hpp": "the widest input the router takes, a capacity",
    "src/kernels/cuda/native_mmvq_mx.cu": "a shared kernel's instance for this width; other widths take the other path",
    "src/vision/vision_kernels.cuh": "an image encoder's fused q, k and v row, not a model width",
}
hits = []
for f in tracked:
    if f.startswith(("src/models/", "include/granite/models/", "include/granite/ggml/", "src/kernels/cpu/ggml/")) or f in WIDTH_OK:
        continue
    if not f.endswith((".cpp", ".hpp", ".cu", ".cuh", ".h", ".inc")):
        continue
    for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if WIDTHS.search(line):
            hits.append(f"{f}:{n}: {line.strip()[:100]}")
fail("shared code holds a model's width", hits)

py = subprocess.check_output(["git", "ls-files", "serve"], cwd=ROOT, text=True).split()
hits = []
for f in py:
    if not f.endswith(".py") or f.startswith(("serve/models/", "serve/tests/")):
        continue
    for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if re.search(r"qwen4exp|mistral5|muse_glimmer|deepseek41|\b24804[456]\b", line):
            hits.append(f"{f}:{n}: {line.strip()[:100]}")
fail("the server names a model outside serve/models", hits)

# The shared kernel headers a model may include: model-agnostic infrastructure and header-only device primitives. A
# model's hot kernels are its own (src/models/<arch>/kernels), so a model includes nothing else of these folders.
SHARED_KERNEL_HEADERS = {"granite/kernels/" + h for h in (
    "pair_sum.hpp", "sampler.hpp", "logprobs.hpp", "elementwise.hpp", "row_norm.hpp", "gqa_attn.hpp", "dense_ops.hpp",
    "pdl.hpp", "peer_exchange.cuh", "peer_exchange.hpp", "prefetch_l2.cuh", "dp4a.hpp", "mx_mma.cuh", "narrow_bf16.cuh",
    "bf16_bits.hpp", "f16_bits.hpp", "q8_1_finite.hpp", "packed_byte.hpp", "window_segs.hpp", "rope_scaling.hpp")}
# What a model includes beyond those until its kernels are its own. An entry leaves the list with the include, and the
# list takes no new one. A model with no entry includes the shared headers alone; None is a model that is not checked.
OTHER_KERNEL_HEADERS = {
    "inkling2": None,
    "mistral5": {"granite/kernels/" + h for h in (
        "bf16_gemv.hpp", "expert_plan.hpp", "iq_kernels.hpp", "native_mmvq.hpp", "router.hpp")},
    "qwen4exp": {"granite/kernels/" + h for h in (
        "bf16_gemv.hpp", "expert_halves.hpp", "gdn_commit.cuh", "gdn_prompt.hpp", "gdn_window.hpp", "iq_kernels.hpp",
        "native_mmvq.hpp", "nvfp4_planes.hpp", "window_gemm.hpp")} | {"granite/prefill/i8_gemm.hpp", "granite/prefill/moe_mmq.hpp"},
}
INCLUDE = re.compile(r'#\s*include\s*"(granite/(?:kernels|prefill)/[^"]+)"')
for m in MODELS:
    others = OTHER_KERNEL_HEADERS.get(m, set())
    if others is None:
        continue
    hits, seen = [], set()
    for f in tracked:
        if not f.startswith((f"src/models/{m}/", f"include/granite/models/{m}/")):
            continue
        for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            found = INCLUDE.search(line)
            if not found:
                continue
            seen.add(found.group(1))
            if found.group(1) not in SHARED_KERNEL_HEADERS | others:
                hits.append(f"{f}:{n}: {found.group(1)}")
    fail(f"model {m} includes a shared kernel header that is not infrastructure or a device primitive", hits)
    fail(f"model {m} no longer includes a header its list still allows (take it out of OTHER_KERNEL_HEADERS)",
         sorted(others - seen))
sys.exit(status)
