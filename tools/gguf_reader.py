"""Minimal GGUF v3 header reader with no ggml or gguf-py dependency.

gguf-py cannot open these files: its quantization enum has no type 42 (`Q2_0`). This is the reference for
`src/artifact/`. It parses the header only; tensor data is never read.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import struct
from typing import Any

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian

# ggml_type values; 42 = Q2_0, the routed-expert encoding, absent from gguf-py; 43 = llama.cpp's F8_E4M3 (one E4M3 code per value, no
# scale: the Hy4 Engram table), named F8_E4M3_RAW here because 44 = F8_E4M3 (one E4M3 code per value,
# the tensor's FP32 scale a separate `<name>.scale`) and 45 = NVFP4_PLANES (NVFP4 as a code plane and a tiled scale plane,
# include/granite/kernels/nvfp4_planes.hpp), granite's own
GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4", 37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8",
    39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3_RAW", 44: "F8_E4M3", 45: "NVFP4_PLANES",
}

# GGUF metadata value types: a scalar's struct format
GGUF_META = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 8: "string", 9: "array", 10: "Q", 11: "q", 12: "d"}

# ggml block geometry per encoding: (block elements, bytes per block); makes tensor byte counts checkable
BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176),
    "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56), "Q1_0": (128, 18), "Q2_0": (64, 18), "MXFP4": (32, 17), "NVFP4": (64, 36), "F8_E4M3": (1, 1), "F8_E4M3_RAW": (1, 1),
    "NVFP4_PLANES": (64, 36),
}


@dataclasses.dataclass
class TensorInfo:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int

    @property
    def elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def expected_bytes(self) -> int | None:
        geom = BLOCK_GEOMETRY.get(self.type_name)
        if geom is None:
            return None
        block_elems, block_bytes = geom
        if self.elements % block_elems:
            return None
        return self.elements // block_elems * block_bytes


class GGUFFile:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.metadata: dict[str, Any] = {}
        self.tensors: list[TensorInfo] = []
        self.version = 0
        self.alignment = 32
        with self.path.open("rb") as fh:
            self._parse(fh)
        self.data_start = self._data_start

    # ------------------------------------------------------------------ internals
    def _parse(self, fh) -> None:
        self._size = os.fstat(fh.fileno()).st_size
        (magic,) = self._unpack(fh, "<I")
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path.name}: not a GGUF file (magic {magic:#x})")
        self.version, n_tensors, n_kv = self._unpack(fh, "<IQQ")
        if self.version != 3:
            raise ValueError(f"{self.path.name}: GGUF v{self.version}, this reader handles v3")
        for _ in range(n_kv):
            key = self._str(fh)
            self.metadata[key] = self._value(fh, self._kind(fh))
        for _ in range(n_tensors):
            name = self._str(fh)
            (n_dims,) = self._unpack(fh, "<I")
            if not 1 <= n_dims <= 4:
                raise ValueError(f"{self.path.name}: tensor {name!r} has {n_dims} dimensions")
            shape = list(self._unpack(fh, f"<{n_dims}Q"))
            type_id, offset = self._unpack(fh, "<IQ")
            self.tensors.append(TensorInfo(name, shape, type_id,
                                           GGML_TYPES.get(type_id, f"type{type_id}"), offset))
        align = self.metadata.get("general.alignment", self.alignment)
        if type(align) is not int or align < 1 or align & (align - 1):
            raise ValueError(f"{self.path.name}: general.alignment is {align!r}, not a power of two")
        self.alignment = align
        pos = fh.tell()
        self._data_start = (pos + self.alignment - 1) // self.alignment * self.alignment

    def _read(self, fh, n: int) -> bytes:
        raw = fh.read(n) if n <= self._size else b""
        if len(raw) != n:
            raise ValueError(f"{self.path.name}: the header runs past the end of the file")
        return raw

    def _unpack(self, fh, fmt: str) -> tuple:
        return struct.unpack(fmt, self._read(fh, struct.calcsize(fmt)))

    def _str(self, fh) -> str:
        (n,) = self._unpack(fh, "<Q")
        return self._read(fh, n).decode("utf-8", "replace")

    def _kind(self, fh) -> str:
        (t,) = self._unpack(fh, "<I")
        if t not in GGUF_META:
            raise ValueError(f"{self.path.name}: unknown metadata type {t}")
        return GGUF_META[t]

    def _value(self, fh, kind: str):
        if kind == "string":
            return self._str(fh)
        if kind == "array":
            elem = self._kind(fh)
            (count,) = self._unpack(fh, "<Q")
            if elem in ("string", "array"):
                return [self._value(fh, elem) for _ in range(count)]
            raw = self._read(fh, count * struct.calcsize(elem))
            return list(struct.unpack(f"<{count}{elem}", raw))
        return self._unpack(fh, "<" + kind)[0]

    # ------------------------------------------------------------------ helpers
    def by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def find(self, needle: str) -> list[TensorInfo]:
        return [t for t in self.tensors if needle in t.name]
