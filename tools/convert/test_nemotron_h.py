"""Tests for checkpoint_nemotron_h.py (convert.py --checkpoint DIR --trunk FILE --gguf FILE) and the units of units32.py, on a
tiny model of the same shape: one layer of each kind.

    python3 tools/convert/test_nemotron_h.py
    python3 -m unittest discover -s tools/convert -p 'test_nemotron_h.py'"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_nemotron_h as N  # noqa: E402
import units32 as U  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402
from test_gguf_muse_glimmer import write_gguf  # noqa: E402

E, V, F, FS, X, MH, MD, S, G, H, D, T = 64, 64, 64, 128, 3, 64, 2, 8, 8, 4, 32, 4
P, INNER = MH * MD, 2 * MH * MD + 2 * G * S + MH
PATTERN = "ME*E"
# what the kernels read (src/models/nemotron_h/kernels/units.cuh): an order that changes here has to change there
ORDER = {"Q5_0": "41fcf340da8ba13f", "Q5_1": "2239987d17442681", "Q8_0": "dbc05c718ff47f24", "BF16": "1c6cb7ac0560d483"}


def bit_map(pack, source_bytes: int, shape) -> np.ndarray:
    """Where `pack` takes each bit of a unit from: the source bit's number, for every output bit."""
    n = source_bytes * 8
    patterns = int(n).bit_length()
    bits = (np.arange(n)[:, None] >> np.arange(patterns) & 1).astype(np.uint8)
    packed = [np.ascontiguousarray(pack(np.packbits(bits[:, i], bitorder="little").reshape(shape))).view(np.uint8).reshape(-1)
              for i in range(patterns)]
    zero = np.ascontiguousarray(pack(np.zeros(shape, np.uint8))).view(np.uint8).reshape(-1)
    got = np.stack([np.unpackbits(p ^ zero, bitorder="little") for p in packed]).astype(np.int64)
    return (got << np.arange(patterns)[:, None]).sum(0)


def unit_maps() -> dict[str, np.ndarray]:
    out = {name: bit_map(lambda b, ty=ty: U.pack(ty, b), U.UNIT[ty], (32, 1, U.BLOCK[ty])) for ty, name in ((U.Q5_0, "Q5_0"), (U.Q5_1, "Q5_1"), (U.Q8_0, "Q8_0"))}
    out["BF16"] = bit_map(lambda b: U.pack_bf16(b.reshape(-1).view("<u2").reshape(32, 16)), 1024, (32, 32))
    return out


class UnitsTest(unittest.TestCase):
    def test_a_unit_keeps_every_bit_of_its_blocks(self):
        for name, m in unit_maps().items():
            np.testing.assert_array_equal(np.sort(m), np.arange(m.size), name)

    def test_the_orders_are_the_ones_the_kernels_read(self):
        self.assertEqual({k: hashlib.sha256(m.astype("<i4").tobytes()).hexdigest()[:16] for k, m in unit_maps().items()}, ORDER)

    def test_unpack_takes_a_unit_back(self):
        rng = np.random.default_rng(1)
        for ty, size in U.BLOCK.items():
            b = rng.integers(0, 256, (96, 5, size), dtype=np.uint8)
            values, scales = U.split_blocks(ty, b)
            got, got_scales = U.unpack(ty, U.pack(ty, b))
            np.testing.assert_array_equal(got, values)
            for x, y in zip(got_scales, scales, strict=True):
                np.testing.assert_array_equal(x, y)

    def test_values_are_the_ones_ggml_reads(self):
        rng = np.random.default_rng(2)
        for ty, at in ((U.Q5_0, 2), (U.Q5_1, 4)):
            b = rng.integers(0, 256, (32, 1, U.BLOCK[ty]), dtype=np.uint8)
            values = U.split_blocks(ty, b)[0]
            for r, j in np.ndindex(32, 32):   # ggml: qs[j] low nibbles are columns 0 .. 15, the high ones 16 .. 31, qh the fifth bits
                q = int(b[r, 0, at + 4 + j % 16]) >> 4 * (j // 16) & 15 | (int(b[r, 0, at + j // 8]) >> j % 8 & 1) << 4
                self.assertEqual(int(values[r, 0, j]), q ^ 16 if ty == U.Q5_0 else q)

    def test_a_lane_finds_its_operands_by_masks(self):
        """The kernel's reading of a 5-bit unit, word by word."""
        rng = np.random.default_rng(3)
        b = rng.integers(0, 256, (32, 1, 24), dtype=np.uint8)
        q, unit = U.split_blocks(U.Q5_1, b)[0][:, 0], U.pack(U.Q5_1, b)[0, 0]
        for g, t in np.ndindex(8, 4):
            lane = 4 * g + t
            w = [int(x) for x in unit[16 * lane:16 * lane + 16].view("<u4")] + [int(unit[512 + 4 * lane:516 + 4 * lane].view("<u4")[0])]
            top, high, mid = 0xf8f8f8f8, 0xe0e0e0e0, 0x18181818
            o = [x & top for x in w] + [w[0] << 5 & high | w[3] << 3 & mid, w[1] << 5 & high | w[4] << 3 & mid,
                                        w[2] << 5 & high | w[3] << 2 & 0x10101010 | w[4] << 1 & 0x08080808]
            for i, x in enumerate(o):
                row, col = 16 * (i // 4) + 8 * (i % 2) + g, 8 * t + 4 * (i // 2 % 2)
                self.assertEqual([x >> 8 * j & 255 for j in range(4)], [8 * int(v) for v in q[row, col:col + 4]])

    def test_sizes_that_are_not_whole_units_are_refused(self):
        for shape in ((16, 1, 22), (32, 1, 24)):
            with self.assertRaises(ValueError):
                U.pack(U.Q5_0, np.zeros(shape, np.uint8))
        with self.assertRaises(ValueError):
            U.pack_bf16(np.zeros((32, 8), np.uint16))


def bf16(rng, *shape) -> np.ndarray:
    return (rng.standard_normal(shape, np.float32).view(np.uint32) >> 16).astype("<u2")


def widen(x) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


class Fixture:
    """The release's directory, its BF16 GGUF in two parts and a GGUF with 5-bit experts."""

    def __init__(self, root: Path):
        rng = np.random.default_rng(7)
        self.dir, self.trunk, self.experts = root / "release", root / "m-bf16-00001-of-00002.gguf", root / "m-Q5.gguf"
        self.dir.mkdir()
        self.config = {
            "model_type": "nemotron_h", "hidden_size": E, "vocab_size": V, "num_hidden_layers": len(PATTERN), "hybrid_override_pattern": PATTERN,
            "num_attention_heads": H, "num_key_value_heads": 2, "head_dim": D, "n_routed_experts": X, "num_experts_per_tok": 2,
            "moe_intermediate_size": F, "moe_shared_expert_intermediate_size": FS, "mamba_num_heads": MH, "mamba_head_dim": MD, "ssm_state_size": S,
            "n_groups": G, "conv_kernel": T, "mlp_hidden_act": "relu2", "mamba_hidden_act": "silu", "attention_bias": False, "mlp_bias": False,
            "use_bias": False, "mamba_proj_bias": False, "use_conv_bias": True, "norm_topk_prob": True, "tie_word_embeddings": False, "n_group": 1,
            "topk_group": 1, "n_shared_experts": 1, "sliding_window": None, "max_position_embeddings": 4096, "norm_eps": 1e-5, "routed_scaling_factor": 2.5}
        # a byte-level vocabulary: a character for every token
        self.tokens = [chr(0x21 + i) for i in range(V - 4)] + ["<s>", "</s>", "<|im_end|>", "<think>"]
        self.write_config(self.config)
        (self.dir / "generation_config.json").write_text(json.dumps({"bos_token_id": V - 4, "eos_token_id": [V - 3, V - 2]}))
        (self.dir / "README.md").write_text("---\nlicense: other\nlicense_name: openmdw-1.1\n---\nA card.\n")
        (self.dir / "chat_template.jinja").write_text("{{ messages }}")
        (self.dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "<|im_end|>", "pad_token": "<|im_end|>", "add_bos_token": False}))
        (self.dir / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(self.tokens[:V - 4])}, "merges": []},
            "added_tokens": [{"id": V - 4 + i, "content": t, "special": t != "<think>"} for i, t in enumerate(self.tokens[V - 4:])],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": N.SPLIT}}, {"type": "ByteLevel"}]}}))
        self.w = {"token_embd.weight": bf16(rng, V, E), "output.weight": bf16(rng, V, E), "output_norm.weight": rng.random(E, np.float32)}
        self.w["output.weight"][5, :32] = 0x0001   # a block of denormals: its scale is zero
        self.blocks = {}
        for l, k in enumerate(PATTERN):
            b = f"blk.{l}."
            self.w[b + "attn_norm.weight"] = rng.random(E, np.float32)
            if k == "M":
                self.w |= {b + "ssm_in.weight": bf16(rng, INNER, E), b + "ssm_out.weight": bf16(rng, E, P),
                           b + "ssm_conv1d.weight": rng.random((P + 2 * G * S, T), np.float32), b + "ssm_conv1d.bias": rng.random(P + 2 * G * S, np.float32),
                           b + "ssm_a": -1 - rng.random((MH, 1), np.float32), b + "ssm_d": rng.random((MH, 1), np.float32),
                           b + "ssm_dt.bias": rng.random(MH, np.float32), b + "ssm_norm.weight": rng.random((G, P // G), np.float32)}
            elif k == "E":
                self.w |= {b + "ffn_gate_inp.weight": rng.random((X, E), np.float32), b + "exp_probs_b.bias": rng.random(X, np.float32),
                           b + "ffn_up_shexp.weight": bf16(rng, FS, E), b + "ffn_down_shexp.weight": bf16(rng, E, FS)}
                self.blocks[b + "ffn_up_exps.weight"] = (U.Q5_0, [E, F, X], rng.integers(0, 256, (X, F, E // 32, 22), dtype=np.uint8))
                down = U.Q5_0 if l == 1 else U.Q5_1
                self.blocks[b + "ffn_down_exps.weight"] = (down, [F, E, X], rng.integers(0, 256, (X, E, F // 32, U.BLOCK[down]), dtype=np.uint8))
            else:
                self.w |= {b + "attn_q.weight": bf16(rng, H * D, E), b + "attn_k.weight": bf16(rng, 2 * D, E), b + "attn_v.weight": bf16(rng, 2 * D, E),
                           b + "attn_output.weight": bf16(rng, E, H * D)}
        self.write_trunk()
        write_gguf(self.experts, self.metadata(), [(n, ty, shape, x.tobytes()) for n, (ty, shape, x) in self.blocks.items()])
        self.sums = root / "SHA256SUMS"
        self.sums.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (self.trunk, self.second(), self.experts)))

    def second(self) -> Path:
        return self.trunk.with_name("m-bf16-00002-of-00002.gguf")

    def metadata(self) -> dict:
        A = "nemotron_h_moe."
        return {"general.architecture": "nemotron_h_moe", A + "block_count": len(PATTERN), A + "embedding_length": E, A + "expert_count": X,
                A + "expert_used_count": 2, "tokenizer.ggml.tokens": self.tokens}

    def write_config(self, c: dict) -> None:
        (self.dir / "config.json").write_text(json.dumps(c))

    def write_trunk(self) -> None:
        # GGUF states a tensor's innermost dimension first, and llama.cpp's converter gives the heads' vectors a leading one
        ts = [(n, 30 if x.dtype == np.uint16 else 0, list(reversed(x.shape)), x.tobytes()) for n, x in self.w.items()]
        write_gguf(self.trunk, self.metadata(), ts[:5])
        write_gguf(self.second(), {"split.no": 1}, ts[5:])

    def convert(self, out: Path, *more: str):
        return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(self.dir), "--trunk", str(self.trunk), "--gguf",
                               str(self.experts), "--out", str(out), *more], capture_output=True, text=True)


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.fx = Fixture(cls.root)
        cls.out = cls.root / "m.granite"
        r = cls.fx.convert(cls.out, "--sums", str(cls.fx.sums))
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.pack = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.pack.read("meta"))
        cls.data = cls.pack.read("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name: str):
        t = self.meta["tensors"][name]
        return t, np.frombuffer(self.data, np.uint8, t["bytes"], t["offset"])

    def f32(self, name: str) -> np.ndarray:
        return self.tensor(name)[1].view("<f4")

    def units(self, name: str, ty: int, rows: int, cols: int):
        t, raw = self.tensor(name)
        self.assertEqual((t["type_id"], int(np.prod(t["shape"]))), (N.UNITS + ty, rows * cols))
        return U.unpack(ty, raw.reshape(rows // 32, cols // 32, U.UNIT[ty]))

    def test_the_file_verifies_and_is_the_same_twice(self):
        self.assertTrue(all(self.pack.verify(n) for n in self.pack.names()))
        again = self.root / "again.granite"
        self.assertEqual(self.fx.convert(again).returncode, 0)
        self.assertEqual(again.read_bytes(), self.out.read_bytes())

    def test_the_experts_blocks_are_whole_and_split_by_hidden_rows(self):
        for l in (1, 3):
            for c in range(2):
                ty, _, up = self.fx.blocks[f"blk.{l}.ffn_up_exps.weight"]
                want = U.split_blocks(ty, up[:, c * F // 2:(c + 1) * F // 2].reshape(X * F // 2, E // 32, -1))
                got = self.units(f"blk.{l}.up.{c}", ty, X * F // 2, E)
                np.testing.assert_array_equal(got[0], want[0])
                np.testing.assert_array_equal(got[1], want[1])
                ty, _, down = self.fx.blocks[f"blk.{l}.ffn_down_exps.weight"]
                want = U.split_blocks(ty, down[:, :, c * F // 64:(c + 1) * F // 64].reshape(X * E, F // 64, -1))
                got = self.units(f"blk.{l}.down.{c}", ty, X * E, F // 2)
                np.testing.assert_array_equal(got[0], want[0])
                np.testing.assert_array_equal(got[1], want[1])
        self.assertEqual(self.meta["checkpoint"]["expert_types"], {"up": ["Q5_0", "Q5_0"], "down": ["Q5_0", "Q5_1"]})

    def test_the_mamba_shares_follow_the_groups(self):
        w = self.fx.w
        x = w["blk.0.ssm_in.weight"]
        z, xx, b, cc, dt = np.split(x, np.cumsum([P, P, G * S, G * S]))
        conv, bias = w["blk.0.ssm_conv1d.weight"], w["blk.0.ssm_conv1d.bias"]
        for c in range(2):
            part = lambda v: np.split(v, 2)[c]
            want = np.concatenate([part(v) for v in (z, xx, b, cc, dt)])
            np.testing.assert_array_equal(self.tensor(f"blk.0.ssm_in.{c}")[1].view("<u2"), U.pack_bf16(want).reshape(-1))
            out = np.split(w["blk.0.ssm_out.weight"], 2, axis=1)[c]
            np.testing.assert_array_equal(self.tensor(f"blk.0.ssm_out.{c}")[1].view("<u2"), U.pack_bf16(np.ascontiguousarray(out)).reshape(-1))
            for name, v in (("ssm_conv", conv), ("ssm_conv_bias", bias)):
                np.testing.assert_array_equal(self.f32(f"blk.0.{name}.{c}"), np.concatenate([part(y) for y in np.split(v, [P, P + G * S])]).reshape(-1))
            for name, src in (("ssm_a", "ssm_a"), ("ssm_d", "ssm_d"), ("ssm_dt_bias", "ssm_dt.bias"), ("ssm_norm", "ssm_norm.weight")):
                np.testing.assert_array_equal(self.f32(f"blk.0.{name}.{c}"), part(w["blk.0." + src]).reshape(-1))

    def test_the_rest_is_rounded_to_eight_bits(self):
        w = self.fx.w

        def near(name: str, want: np.ndarray):
            q, (d,) = self.units(name, U.Q8_0, *want.shape)
            d = d.view(np.float16).astype(np.float32)
            np.testing.assert_allclose(d, np.abs(want.reshape(*d.shape, 32)).max(-1) / 127, rtol=1e-3, atol=1e-9)
            off = np.abs(q.view(np.int8) * d[..., None] - want.reshape(*d.shape, 32)) / np.maximum(d[..., None], 1e-20)
            self.assertLess(off.max(), 0.57)   # half a step, and the scale's rounding to fp16 at 127 steps
        self.assertFalse(self.units("output.0", U.Q8_0, V // 2, E)[0][5, 0].any())
        for c in range(2):
            near(f"output.{c}", np.split(widen(w["output.weight"]), 2)[c])
            near(f"blk.1.shared_up.{c}", np.split(widen(w["blk.1.ffn_up_shexp.weight"]), 2)[c])
            near(f"blk.1.shared_down.{c}", np.split(widen(w["blk.1.ffn_down_shexp.weight"]), 2, axis=1)[c])
            near(f"blk.2.attn_in.{c}", np.concatenate([np.split(widen(w[f"blk.2.attn_{k}.weight"]), 2)[c] for k in "qkv"]))
            near(f"blk.2.attn_out.{c}", np.split(widen(w["blk.2.attn_output.weight"]), 2, axis=1)[c])

    def test_whole_tensors_are_copied(self):
        w = self.fx.w
        np.testing.assert_array_equal(self.tensor("token_embd")[1].view("<u2"), w["token_embd.weight"].reshape(-1))
        for name, src in (("output_norm", "output_norm.weight"), ("blk.0.norm", "blk.0.attn_norm.weight"), ("blk.1.router", "blk.1.ffn_gate_inp.weight"),
                          ("blk.3.router_bias", "blk.3.exp_probs_b.bias")):
            np.testing.assert_array_equal(self.f32(name), w[src].reshape(-1))

    def test_the_settings_and_the_sources(self):
        kv = self.meta["gguf_kv"]
        self.assertEqual((kv["nemotron_h.block_pattern"], kv["nemotron_h.eos_token_ids"], kv["general.sampling.temp"]), (PATTERN, [V - 3, V - 2], 1.0))
        self.assertEqual((kv["tokenizer.ggml.pre"], kv["tokenizer.ggml.add_bos_token"], kv["general.license"]), ("nemotron_h", False, "openmdw-1.1"))
        self.assertEqual([s["sha256"] for s in self.meta["sources"]], [l.split()[0] for l in self.fx.sums.read_text().splitlines()])

    def test_a_full_disk_leaves_no_file(self):
        out = self.root / "full" / "m.granite"
        out.parent.mkdir()
        self.assertEqual(left_by_a_full_disk(lambda: self.fx.convert(out), out), [])

    def refused(self, message: str, *more: str):
        out = self.root / "refused.granite"
        r = self.fx.convert(out, *more)
        self.assertNotEqual(r.returncode, 0, message)
        self.assertIn(message, r.stdout + r.stderr)
        self.assertFalse(out.exists() or Path(str(out) + ".partial").exists())

    def test_a_source_that_does_not_match_its_sum_is_refused(self):
        bad = self.root / "BADSUMS"
        bad.write_text(self.fx.sums.read_text().replace(self.fx.sums.read_text()[:8], "00000000", 1))
        self.refused("SHA-256", "--sums", str(bad))

    def test_another_model_is_refused(self):
        try:
            for change, message in (({"mlp_hidden_act": "silu"}, "mlp_hidden_act"), ({"hybrid_override_pattern": "MEE*"}, "ssm_in"),
                                    ({"num_experts_per_tok": 3}, "expert_used_count"), ({"moe_intermediate_size": 96}, "widths")):
                self.fx.write_config(self.fx.config | change)
                self.refused("" if message == "ssm_in" else message)
        finally:
            self.fx.write_config(self.fx.config)

    def test_experts_of_another_type_are_refused(self):
        saved = self.fx.experts.read_bytes()
        try:
            ts = [(n, ty, shape, x.tobytes()) for n, (ty, shape, x) in self.fx.blocks.items()]
            ts[0] = (ts[0][0], 8, ts[0][2], bytes(X * F * E // 32 * 34))
            write_gguf(self.fx.experts, self.fx.metadata(), ts)
            self.refused("ffn_up_exps")
        finally:
            self.fx.experts.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
