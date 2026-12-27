"""Tests for gguf_muse_glimmer.py (convert.py --checkpoint DIR --gguf FILE) and the block orders of iq_frag.py: the tiny
checkpoint of test_checkpoint_muse_glimmer.py with a GGUF of the same shape whose projections go through every type.

    python3 tools/convert/test_gguf_muse_glimmer.py
    python3 -m unittest discover -s tools/convert -p 'test_gguf_muse_glimmer.py'"""
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_muse_glimmer as M  # noqa: E402
import gguf_muse_glimmer as G  # noqa: E402
import iq_frag as F  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint_muse_glimmer import E, F as FF, HD, LAYERS, NH, NKV, QD, TOKENS, TYPES, V, Fixture  # noqa: E402

SHARES = (("attn_q", QD, E), ("attn_gate", QD, E), ("attn_k", NKV * HD, E), ("attn_v", NKV * HD, E),
          ("attn_output", E, QD), ("ffn_gate", FF, E), ("ffn_up", FF, E), ("ffn_down", E, FF))
VOCAB = TOKENS + [f"[PAD{i}]" for i in range(len(TOKENS), V)]
# what the products read (granite/kernels/iq_tile.cuh): an order that changes here has to change there
ORDER = {"IQ1_S": "74f30e79f6c0ba93", "IQ1_M": "ddf6fb2d7a8fb0c2", "IQ2_XXS": "7700f64548a99152", "IQ2_XS": "63a2758a0754d083",
         "IQ2_S": "423078938cbba889", "Q2_K": "fc417a774128f20f", "IQ3_XXS": "a37c849416933a48", "IQ3_S": "a9dcf5ccf52685c8",
         "Q3_K": "ac5c3073a0b92f62", "IQ4_XS": "4207cfb6330cb7df", "Q4_K": "bbaa2267c319af80", "Q8_0": "edd503b4a163ea8d",
         "Q2_0": "fc4aaa688b861738", "Q1_0": "5789d5c57dd6faa8"}


def bit_map(ty: int) -> np.ndarray:
    """Where pack() takes each of a tile's bits from: the source bit's number, for every output bit."""
    n = 16 * F.BYTES[ty] * 8
    patterns = int(n).bit_length()
    bits = (np.arange(n)[:, None] >> np.arange(patterns + 1) & 1).astype(np.uint8)   # the last pattern is all zero
    bits[:, patterns] = 0
    blocks = np.packbits(bits.reshape(16, -1, 8, patterns + 1), axis=2, bitorder="little")[:, :, 0]
    out = F.pack(ty, np.ascontiguousarray(np.moveaxis(blocks, 2, 1)))[0]
    got = np.unpackbits(out ^ out[patterns], axis=1, bitorder="little")[:patterns].astype(np.int64)
    return (got << np.arange(patterns)[:, None]).sum(0)


def gguf_value(v):
    if isinstance(v, bool):
        return 7, struct.pack("<B", v)
    if isinstance(v, int):
        return (4, struct.pack("<I", v)) if v >= 0 else (5, struct.pack("<i", v))
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, str):
        return 8, struct.pack("<Q", len(v.encode())) + v.encode()
    parts = [gguf_value(x) for x in v]
    return 9, struct.pack("<IQ", parts[0][0], len(parts)) + b"".join(p[1] for p in parts)


def write_gguf(path: Path, kv: dict, tensors) -> None:
    """tensors: (name, type id, shape as GGUF states it, bytes)"""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        ty, raw = gguf_value(v)
        head += text(k) + struct.pack("<I", ty) + raw
    data = b""
    for name, ty, shape, raw in tensors:
        head += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", ty, len(data))
        data += raw + bytes(-len(raw) % 32)
    path.write_bytes(head + bytes(-len(head) % 32) + data)


def metadata() -> dict:
    A = "muse-glimmer."
    return {"general.architecture": "muse-glimmer", "general.name": "tiny GSQ", A + "block_count": LAYERS,
            A + "embedding_length": E, A + "feed_forward_length": FF, A + "attention.head_count": NH,
            A + "attention.head_count_kv": NKV, A + "attention.key_length": HD, A + "attention.sliding_window": 64,
            A + "attention.sliding_window_pattern": [t == "sliding_attention" for t in TYPES], A + "rope.freq_base": 500000.0,
            A + "logit_scale": 0.25, A + "final_logit_softcapping": 20.0, A + "attention.layer_norm_rms_epsilon": 1e-5,
            "tokenizer.ggml.tokens": VOCAB}


def convert(ckpt: Path, gguf: Path, out: Path, *more: str):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ckpt), "--gguf", str(gguf), "--out",
                           str(out), "--workers", "2", *more], capture_output=True, text=True)


class OrderTest(unittest.TestCase):
    def test_an_order_keeps_every_bit_of_a_tile(self):
        for ty in F.BYTES:
            m = bit_map(ty)
            np.testing.assert_array_equal(np.sort(m), np.arange(m.size), F.NAME[ty])

    def test_the_orders_are_the_ones_the_kernels_read(self):
        self.assertEqual({F.NAME[ty]: hashlib.sha256(bit_map(ty).astype("<i4").tobytes()).hexdigest()[:16] for ty in F.BYTES}, ORDER)

    def test_a_tile_takes_its_own_rows_and_blocks(self):
        rng = np.random.default_rng(3)
        for ty, size in F.BYTES.items():
            b = rng.integers(0, 256, (48, 3, size), dtype=np.uint8)
            whole = F.pack(ty, b)
            for tile in range(3):
                for k in range(3):
                    np.testing.assert_array_equal(whole[tile, k], F.pack(ty, b[16 * tile:16 * tile + 16, k:k + 1])[0, 0], F.NAME[ty])

    def test_a_signed_order_holds_the_blocks_indices_signs_and_scales(self):
        rng = np.random.default_rng(4)
        for ty, to in F.SIGNED.items():
            low = 9 if ty == F.IQ3_S else 8
            b = rng.integers(0, 256, (32, 2, F.BYTES[ty]), dtype=np.uint8)
            tiles = F.pack(to, b)
            self.assertEqual(tiles.shape, (2, 2, 16 * F.PACKED[to]))
            for row, block, step, j in np.ndindex(32, 2, 8, 8):   # j: a grid index's four columns of the step's 32
                raw, tile, r, g = b[row, block], tiles[row // 16, block], row % 16 // 8, row % 8
                if ty == F.IQ3_S:
                    index = int(raw[2 + 8 * step + j]) | (int(raw[66 + step]) >> j & 1) << 8
                    signs = int(raw[74 + 4 * step + j // 2]) >> 4 * (j & 1) & 15
                    scale = int(raw[106 + step // 2]) >> 4 * (step & 1) & 15
                else:
                    aux = int(raw[66 + 4 * step:70 + 4 * step].view("<u4")[0])
                    seven = aux >> 7 * (j // 2) & 127
                    index, scale = int(raw[2 + 8 * step + j]), aux >> 28
                    signs = (seven | seven.bit_count() % 2 << 7) >> 4 * (j & 1) & 15
                lane, words = 4 * g + j // 2, tile.view("<u4")
                own = [words[128 * (w // 4) + (lane * 4 + w % 4 if w < 12 else lane)] for w in range(low + 4)]
                bits = sum(int(w) << 32 * i for i, w in enumerate(own))
                self.assertEqual(bits >> (low + 4) * (4 * step + 2 * r + (j & 1)) & (1 << low + 4) - 1, index | signs << low)
                shared = words[32 * (low + 4):]
                self.assertEqual(int(shared[2 * g + r]) >> 4 * step & 15, scale)
                self.assertEqual(int(shared[16 + g]) >> 16 * r & 0xffff, int(raw[:2].view("<u2")[0]))

    def test_a_size_that_is_not_the_types_is_refused(self):
        with self.assertRaises(ValueError):
            F.pack(F.IQ3_S, np.zeros((16, 1, 98), np.uint8))
        with self.assertRaises(ValueError):
            F.pack(F.IQ3_S, np.zeros((8, 1, 110), np.uint8))


class ColumnsTest(unittest.TestCase):
    def test_the_columns_that_stand_out_are_taken_apart(self):
        x = np.random.default_rng(5).uniform(0, 1, 1024).astype("<f4")
        out = np.random.default_rng(6).choice(1024, G.APART, replace=False)
        x[out] = np.linspace(100, 5000, G.APART)   # each far above the rest of its group, and from the next of them
        np.testing.assert_array_equal(G.columns_apart(x), np.sort(out))

    def test_a_group_whose_largest_are_alike_gives_none(self):
        x = np.random.default_rng(7).uniform(0, 1, 512).astype("<f4")
        x[:256] = 1e6   # taking one of them apart leaves the step as it was
        x[256:256 + G.APART] = np.linspace(100, 5000, G.APART)
        np.testing.assert_array_equal(G.columns_apart(x), np.arange(256, 256 + G.APART))


class GgufTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ckpt = root / "ckpt"
        cls.ckpt.mkdir()
        Fixture(cls.ckpt)
        rng = np.random.default_rng(17)
        cls.raw, cls.tensors, types = {}, [], list(F.BYTES)
        types[5:5] = F.SIGNED   # the first layer's ffn_gate and ffn_up: the types with a signed order

        def add(name, ty, shape, raw):
            cls.raw[name] = (ty, raw)
            cls.tensors.append((name, ty, shape, raw.tobytes()))
        add("token_embd.weight", M.BF16, [E, V], rng.integers(0, 256, E * V * 2, dtype=np.uint8))
        for l in range(LAYERS):
            for i, (name, rows, cols) in enumerate(SHARES):
                ty = types[(l * len(SHARES) + i) % len(types)]
                add(f"blk.{l}.{name}.weight", ty, [cols, rows], rng.integers(0, 256, (rows, cols // 256, F.BYTES[ty]), dtype=np.uint8))
            for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                add(f"blk.{l}.{name}.weight", M.F32, [E], rng.normal(1, 0.1, E).astype("<f4"))
            add(f"blk.{l}.attn_q_norm.weight", M.F32, [HD], np.full(HD, 3.87, "<f4"))
            add(f"blk.{l}.attn_k_norm.weight", M.F32, [HD], np.ones(HD, "<f4"))
        add("output_norm.weight", M.F32, [E], rng.normal(1, 0.1, E).astype("<f4"))
        add("output.weight", F.IQ4_XS, [E, V], rng.integers(0, 256, (V, E // 256, F.BYTES[F.IQ4_XS]), dtype=np.uint8))
        cls.file = root / "tiny-IQ3_S.gguf"
        write_gguf(cls.file, metadata(), cls.tensors)
        cls.sums = {f"blk.{l}.{name}": rng.uniform(0, 1, n).astype("<f4") for l in range(LAYERS)
                    for name, n in (("attn_q", E), ("attn_output", QD), ("ffn_gate", E))}
        cls.imatrix = root / "imatrix.gguf"
        write_gguf(cls.imatrix, {"general.type": "imatrix"}, cls.matrix(cls.sums))
        cls.meta, cls.data = cls.read(root / "tiny.granite")
        cls.meta_apart, cls.data_apart = cls.read(root / "apart.granite", "--imatrix", str(cls.imatrix))

    @staticmethod
    def matrix(sums):
        return [(f"{k}.weight.in_sum2", M.F32, [v.size, 1], v.tobytes()) for k, v in sums.items()]

    @classmethod
    def read(cls, out, *more):
        r = convert(cls.ckpt, cls.file, out, *more)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        mf = ModelFile(str(out))
        return json.loads(mf.read("meta")), mf.read("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def share(self, name):
        t = self.meta["tensors"][name]
        return t, np.frombuffer(self.data[t["offset"]:t["offset"] + t["bytes"]], np.uint8)

    def test_the_settings_name_the_format(self):
        kv, A = self.meta["gguf_kv"], "muse_glimmer.quant."
        self.assertEqual([kv[A + k] for k in ("weight_format", "weight_group", "kv_group", "kv_bits", "recipe")],
                         ["gguf", 256, 32, 8, "tiny GSQ"])
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), V)
        self.assertEqual((self.meta["name"], kv["general.name"]), ("tiny GSQ-IQ3_S",) * 2)

    def test_a_cards_share_is_its_rows_or_columns_block_for_block(self):
        seen = set()
        for l in range(LAYERS):
            for name, rows, cols in SHARES:
                ty, b = self.raw[f"blk.{l}.{name}.weight"]
                if name in ("attn_q", "attn_k"):   # GGUF row 2 i + j of a head is the release's row i + 64 j
                    heads = rows // HD
                    b = b[[h * HD + 2 * i + j for h in range(heads) for j in range(2) for i in range(HD // 2)]]
                for c in range(2):
                    by_columns = name in ("attn_output", "ffn_down")
                    n = cols // 512 if by_columns else rows // 2
                    want = b[:, c * n:(c + 1) * n] if by_columns else b[c * n:(c + 1) * n]
                    t, raw = self.share(f"blk.{l}.{'attn_out' if name == 'attn_output' else name}.{c}")
                    order = F.SIGNED.get(ty, ty) if name in ("ffn_gate", "ffn_up") else ty
                    seen.add(order)
                    self.assertEqual((t["type_id"], t["shape"]), (M.GGUF_FRAG + order, [want.shape[1] * 256, want.shape[0]]), name)
                    np.testing.assert_array_equal(raw, F.pack(order, np.ascontiguousarray(want)).ravel(), name)
        self.assertLessEqual(set(F.SIGNED.values()), seen)

    def test_an_importance_matrix_adds_the_columns_apart_and_nothing_else(self):
        tensors, key = self.meta_apart["tensors"], "muse_glimmer.quant.columns_apart"
        self.assertNotIn(key, self.meta["gguf_kv"])
        self.assertEqual({k: v for k, v in self.meta_apart["gguf_kv"].items() if k != key}, self.meta["gguf_kv"])
        self.assertEqual(self.meta_apart["gguf_kv"][key], G.APART)
        self.assertEqual([s["path"] for s in self.meta_apart["sources"]], [self.file.name, self.imatrix.name])
        part = lambda data, t: data[t["offset"]:t["offset"] + t["bytes"]]
        for name, t in self.meta["tensors"].items():
            self.assertEqual(part(self.data, t), part(self.data_apart, tensors[name]), name)
        want = {}
        for l in range(LAYERS):
            b = f"blk.{l}."
            want |= {b + "attn_in.apart": self.sums[b + "attn_q"], b + "ffn_in.apart": self.sums[b + "ffn_gate"],
                     b + "attn_out.apart.0": self.sums[b + "attn_output"][:QD // 2],
                     b + "attn_out.apart.1": self.sums[b + "attn_output"][QD // 2:]}
        self.assertEqual(set(tensors) - set(self.meta["tensors"]), set(want))
        for name, sums in want.items():
            t = tensors[name]
            self.assertEqual((t["type_id"], t["type"], t["shape"]), (M.I32, "I32", [G.APART]))
            np.testing.assert_array_equal(np.frombuffer(part(self.data_apart, t), "<i4"), G.columns_apart(sums), name)

    def test_the_embedding_and_the_norms_are_copied_as_stored(self):
        names = {"token_embd": "token_embd", "output_norm": "output_norm"}
        for l in range(LAYERS):
            names |= {f"blk.{l}.{a}": f"blk.{l}.{b}" for a, b in (("attn_norm", "attn_norm"), ("attn_post_norm", "post_attention_norm"),
                                                               ("ffn_norm", "ffn_norm"), ("ffn_post_norm", "post_ffw_norm"))}
        for to, src in names.items():
            t, raw = self.share(to)
            ty, want = self.raw[src + ".weight"]
            self.assertEqual((t["type_id"], raw.tobytes()), (ty, want.tobytes()), to)

    def refused(self, kv, tensors, says, cut=0, sums=None):
        with tempfile.TemporaryDirectory() as tmp:
            file, out = Path(tmp) / "x.gguf", Path(tmp) / "x.granite"
            write_gguf(file, kv, tensors)
            if cut:
                file.write_bytes(file.read_bytes()[:-cut])
            more = []
            if sums is not None:
                write_gguf(Path(tmp) / "i.gguf", {"general.type": "imatrix"}, self.matrix(sums))
                more = ["--imatrix", str(Path(tmp) / "i.gguf")]
            r = convert(self.ckpt, file, out, *more)
            self.assertNotEqual(r.returncode, 0, says)
            self.assertIn(says, r.stdout + r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertFalse(out.exists(), says)

    def test_a_file_of_another_model_or_not_whole_is_refused(self):
        kv, t = metadata(), self.tensors
        self.refused(kv | {"general.architecture": "llama"}, t, "not muse-glimmer")
        self.refused(kv | {"muse-glimmer.rope.freq_base": 10000.0}, t, "rope.freq_base")
        self.refused(kv | {"tokenizer.ggml.tokens": VOCAB[::-1]}, t, "vocabulary")
        self.refused(kv, t[:-1], "no tensor output.weight")
        self.refused(kv, t + t[-1:], "two tensors of one name")
        self.refused(kv, t, "not whole", cut=64)
        self.refused(kv, [(n, M.F32, s, r) if n == "output.weight" else (n, ty, s, r) for n, ty, s, r in t], "no layout for")

    def test_a_matrix_of_another_model_is_refused(self):
        kv, t, name = metadata(), self.tensors, "blk.1.ffn_gate"
        self.refused(kv, t, "no mean squares of blk.1.ffn_gate", sums={k: v for k, v in self.sums.items() if k != name})
        self.refused(kv, t, "no mean squares of blk.1.ffn_gate", sums=self.sums | {name: self.sums[name][:-1]})
        self.refused(kv, t, "not mean squares", sums=self.sums | {name: np.full(E, np.nan, "<f4")})
        self.refused(kv, t, "not mean squares", sums=self.sums | {name: np.zeros(E, "<f4")})


if __name__ == "__main__":
    unittest.main()
