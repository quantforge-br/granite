"""Tests for checkpoint_hy_v4_flash.py (convert.py --checkpoint DIR --gguf FILE) on a tiny model of the same shape: a dense
layer, one with the n-gram table, a sliding window and one that chooses positions.

    python3 tools/convert/test_hy_v4_flash.py
    python3 -m unittest discover -s tools/convert -p 'test_hy_v4_flash.py'"""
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
import checkpoint_hy_v4_flash as H  # noqa: E402
import iq_frag as F  # noqa: E402
import units32 as U  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_model_file import left_by_a_full_disk  # noqa: E402
from test_gguf_muse_glimmer import write_gguf  # noqa: E402
from test_nemotron_h import bf16  # noqa: E402

E, V, FF, QA, KV, R, D, VD, M, FX, X, T = 256, 128, 128, 256, 64, 64, 80, 256, 256, 512, 32, 16
HEADS, WINDOW = [2, 2, 4], [False, False, True]
IH, ID, POOL, ORDER, GRAMS, ENGRAM = 2, 32, 4, 3, 2, 1
COLS = (ORDER - 1) * GRAMS
DRAFT_FF, RANK, BLOCK = 512, 128, 4                        # the drafter's, of one layer that reads layer 1
TEMPLATE = "{{ messages }}"


class Fixture:
    """The release's directory and a GGUF whose blocks are random bits."""

    def __init__(self, root: Path):
        self.rng = np.random.default_rng(11)
        self.dir, self.gguf, self.mmproj, self.drafter = root / "release", root / "m-IQ2_XXS.gguf", root / "mmproj.gguf", root / "dfly-BF16.gguf"
        self.dir.mkdir()
        self.tokens = [chr(0x21 + i) if i < 90 else f"<t{i}>" for i in range(V)]
        self.config = {"model_type": "hy_v4_flash", "text_config": {
            "num_hidden_layers": 3, "hidden_size": E, "vocab_size": V, "intermediate_size": FF, "first_k_dense_replace": 1, "q_lora_rank": QA,
            "kv_lora_rank": KV, "qk_head_dim": D, "qk_rope_head_dim": R, "v_head_dim": VD, "n_routed_experts": X, "moe_intermediate_size": FX,
            "routed_expert_hidden_size": M, "hc_mult": 4, "index_n_heads": IH, "index_head_dim": ID, "compressed_indexer_compress_ratio": POOL,
            "swa_pattern": [int(w) for w in WINDOW], "engram_layer_ids": [ENGRAM + 1], "engram_max_ngram_size": ORDER, "engram_n_head_per_ngram": GRAMS}}
        self.write_config(self.config)
        (self.dir / "chat_template.jinja").write_text(TEMPLATE)
        (self.dir / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(self.tokens[:100])}, "merges": []},
                                                             "added_tokens": [{"id": i, "content": self.tokens[i]} for i in range(100, 120)]}))
        A = "hy_v4_flash."
        self.kv = {"general.architecture": "hy_v4_flash", "general.name": "tiny", "general.sampling.temp": 0.5, "general.license.name": "a-license",
                   A + "block_count": 3, A + "embedding_length": E, A + "vocab_size": V, A + "feed_forward_length": FF, A + "leading_dense_block_count": 1,
                   A + "attention.head_count": HEADS, A + "attention.q_lora_rank": QA, A + "attention.kv_lora_rank": KV, A + "rope.dimension_count": R,
                   A + "attention.key_length_mla": D, A + "attention.value_length_mla": VD, A + "attention.sliding_window_pattern": WINDOW,
                   A + "expert_count": X, A + "expert_feed_forward_length": FX, A + "expert_latent_length": M, A + "hyper_connection.count": 4,
                   A + "attention.indexer.head_count": IH, A + "attention.indexer.key_length": ID, A + "attention.indexer.kpool": POOL,
                   A + "ple.layers": [ENGRAM], A + "ple.ngram_size": ORDER, A + "ple.heads_per_ngram": GRAMS, A + "embedding_length_per_layer_input": T,
                   A + "rope.freq_base": 1e4, A + "attention.layer_norm_rms_epsilon": 1e-5, A + "attention.indexer.top_k": 8,
                   A + "engram.token_map": [-1 if i % 9 == 0 else 7 * i for i in range(V)],
                   "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "hy_v4", "tokenizer.ggml.tokens": self.tokens,
                   "tokenizer.ggml.token_type": [1] * V, "tokenizer.ggml.merges": ["! !"], "tokenizer.chat_template": TEMPLATE}
        self.t: dict[str, tuple[int, list[int], np.ndarray]] = {}
        self.make()
        self.write()
        self.model, self.t = self.t, {}
        self.make_drafter()
        self.draft, self.t = self.t, self.model
        self.write_drafter()
        self.mmproj.write_bytes(b"GGUF" + bytes(self.rng.integers(0, 256, 5000, np.uint8)))
        self.sums = root / "SHA256SUMS"
        self.sums.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (self.gguf, self.drafter, self.mmproj)))

    def make_drafter(self) -> None:
        A = H.DRAFT + "."
        shared = ("attention.q_lora_rank", "attention.kv_lora_rank", "attention.key_length_mla", "attention.value_length_mla", "rope.dimension_count", "embedding_length",
                  "rope.freq_base", "attention.layer_norm_rms_epsilon")
        self.draft_kv = {A + k: self.kv["hy_v4_flash." + k] for k in shared} | {
            "general.architecture": H.DRAFT, "tokenizer.ggml.tokens": self.tokens, "tokenizer.ggml.mask_token_id": 9, A + "schema_version": 2, A + "mtp_fusion": "fuse012",
            A + "rope_layout": "norm_adjacent", A + "has_confidence_head": True, A + "attention.causal": True, A + "target_index_top_k": 8, A + "target_kv_layers": [1],
            A + "target_index_layers": [1], A + "block_count": 1, A + "attention.head_count": HEADS[1], A + "feed_forward_length": DRAFT_FF, A + "logit_correction_rank": RANK,
            A + "block_size": BLOCK}
        self.latents("blk.0.", HEADS[1])
        self.half("blk.0.attn_q_b", QA, HEADS[1] * D), self.half("blk.0.attn_gate", E, HEADS[1] * VD), self.half("blk.0.attn_output", HEADS[1] * VD, E)
        self.half("blk.0.ffn_gate", E, DRAFT_FF), self.half("blk.0.ffn_up", E, DRAFT_FF), self.half("blk.0.ffn_down", DRAFT_FF, E)
        for n in ("blk.0.attn_norm", "blk.0.post_attention_norm", "blk.0.ffn_norm", "output_norm", "dfly_fusion_enorm", "dfly_fusion_hnorm", "dfly_fusion_gate",
                  "dfly_fusion_gate1", "dfly_fusion_gate2", "dfly_correction_enorm", "dfly_correction_hnorm"):
            self.f32(n + ".weight", E)
        for n in ("dfly_fusion_eh", "dfly_correction_gate", "dfly_correction_up"):
            self.half(n, 2 * E, E)
        self.half("dfly_correction_down", E, RANK), self.half("dfly_correction_out", RANK, V), self.f32("dfly_correction_scale.weight", BLOCK - 1)
        self.f32("dfly_confidence.weight", E + RANK), self.f32("dfly_confidence.bias", 1)

    def latents(self, b: str, heads: int) -> None:
        self.half(b + "attn_q_a", E, QA), self.f32(b + "attn_q_a_norm.weight", QA)
        self.half(b + "attn_kv_a_mqa", E, KV + R), self.f32(b + "attn_kv_a_norm.weight", KV)
        self.half(b + "attn_k_b", D - R, KV, heads), self.half(b + "attn_v_b", KV, VD, heads)
        self.f32(b + "attn_sinks.weight", heads)

    def f32(self, name: str, *shape) -> None:
        self.t[name] = (H.F32, list(shape), self.rng.random(tuple(reversed(shape)), np.float32))

    def half(self, name: str, *shape) -> None:
        self.t[name + ".weight"] = (H.BF16, list(shape), bf16(self.rng, *reversed(shape)))

    def quant(self, name: str, ty: int, *shape) -> None:
        self.t[name + ".weight"] = (ty, list(shape), self.rng.integers(0, 256, tuple(reversed(shape[1:])) + (shape[0] // 256, F.BYTES[ty]), np.uint8))

    def make(self) -> None:
        self.half("token_embd", E, V)
        for l, heads in enumerate(HEADS):
            b = f"blk.{l}."
            for n in ("hc_attn", "hc_ffn"):
                self.f32(b + n + "_fn.weight", 4 * E, 8), self.f32(b + n + "_base.weight", 8), self.f32(b + n + "_scale.weight", 2)
            for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                self.f32(b + n + ".weight", E)
            self.latents(b, heads)
            self.quant(b + "attn_q_b", F.Q8_0, QA, heads * D)
            self.quant(b + "attn_gate", F.IQ4_XS if l else F.Q4_K, E, heads * VD), self.quant(b + "attn_output", F.Q4_K, heads * VD, E)
            if not WINDOW[l]:
                i, c = b + "indexer.", b + "indexer_compressor_"
                self.half(i + "attn_k", E, ID), self.f32(i + "k_norm.weight", ID), self.half(i + "attn_q_b", QA, IH * ID), self.f32(i + "proj.weight", E, IH)
                self.half(c + "value", ID, ID), self.half(c + "gate", ID, ID), self.f32(c + "ape.weight", ID, POOL), self.f32(c + "norm.weight", ID)
            if l == ENGRAM:
                e = b + "engram_"
                self.half(e + "kv", COLS * T, 5 * E), self.f32(e + "kv_b.weight", E, 5), self.f32(e + "lookup_norm.weight", T, COLS)
                self.f32(e + "gate.weight", E, 4), self.f32(e + "hc_scale.weight", E, 4), self.f32(e + "pre_gamma.weight", E)
            if not l:
                self.half(b + "ffn_gate", E, FF), self.half(b + "ffn_up", E, FF), self.half(b + "ffn_down", FF, E)
                continue
            x = bf16(self.rng, X, E).astype(np.uint32) << 16
            self.t[b + "ffn_gate_inp.weight"] = (H.F32, [E, X], x.view(np.float32))
            self.f32(b + "exp_probs_b.bias", X)
            self.half(b + "ffn_routed_down", E, M), self.half(b + "ffn_routed_up", M, E)
            for n in ("gate", "up"):
                self.quant(b + f"ffn_{n}_shexp", F.Q8_0, E, FX), self.quant(b + f"ffn_{n}_exps", (F.Q1_0, F.IQ2_XXS)[l - 1], M, FX, X)
            self.quant(b + "ffn_down_shexp", F.Q8_0, FX, E), self.quant(b + "ffn_down_exps", (F.IQ2_S, F.Q1_0)[l - 1], FX, M, X)
        self.f32("output_hc_fn.weight", 4 * E, 4), self.f32("output_hc_base.weight", 4), self.f32("output_hc_scale.weight", 1)
        self.f32("output_norm.weight", E)
        self.quant("output", F.IQ3_S, E, V)

    def write(self, change=None) -> None:
        write_gguf(self.gguf, self.kv, [(n, ty, shape, x.tobytes()) for n, (ty, shape, x) in (self.t | (change or {})).items()])

    def write_drafter(self, **change) -> None:
        kv = self.draft_kv | {H.DRAFT + "." + k: v for k, v in change.items()}
        write_gguf(self.drafter, kv, [(n, ty, shape, x.tobytes()) for n, (ty, shape, x) in self.draft.items()])

    def write_config(self, c: dict) -> None:
        (self.dir / "config.json").write_text(json.dumps(c))

    def convert(self, out: Path, *more: str):
        return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(self.dir), "--gguf", str(self.gguf), "--out", str(out), *more],
                              capture_output=True, text=True)


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.fx = Fixture(cls.root)
        cls.out = cls.root / "m.granite"
        cls.args = ("--sums", str(cls.fx.sums), "--mmproj", str(cls.fx.mmproj), "--drafter", str(cls.fx.drafter), "--name", "A name")
        r = cls.fx.convert(cls.out, *cls.args)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.pack = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.pack.read("meta"))
        cls.data = cls.pack.read("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def held(self, name: str, type_id: int, *shape) -> np.ndarray:
        t = self.meta["tensors"][name]
        self.assertEqual((t["type_id"], t["shape"]), (type_id, list(shape)), name)
        return np.frombuffer(self.data, np.uint8, t["bytes"], t["offset"])

    def source(self, name: str) -> np.ndarray:
        return self.fx.t[name][2]

    def tiles(self, ty: int, blocks: np.ndarray) -> np.ndarray:
        return F.pack(ty, np.ascontiguousarray(blocks)).reshape(-1)

    def test_the_file_verifies_and_is_the_same_twice(self):
        self.assertTrue(all(self.pack.verify(n) for n in self.pack.names()))
        again = self.root / "again.granite"
        self.assertEqual(self.fx.convert(again, *self.args).returncode, 0)
        self.assertEqual(again.read_bytes(), self.out.read_bytes())

    def test_a_card_has_its_half_of_every_expert(self):
        for l in (1, 2):
            b = f"blk.{l}."
            tin, _, gate = self.fx.t[b + "ffn_gate_exps.weight"]
            up, (tout, _, down) = self.source(b + "ffn_up_exps.weight"), self.fx.t[b + "ffn_down_exps.weight"]
            for c in range(2):
                got = self.held(b + f"expert_in.{c}", H.TILES + tin, M, FX, X).reshape(X, FX // 32, 2, M // 256, -1)
                half, cols = slice(c * FX // 2, (c + 1) * FX // 2), slice(c * FX // 512, (c + 1) * FX // 512)
                for x, i in ((0, 0), (X - 1, FX // 32 - 1), (5, 3)):
                    rows = slice(16 * i, 16 * i + 16)
                    np.testing.assert_array_equal(got[x, i, 0].reshape(-1), self.tiles(tin, gate[x, half][rows]))
                    np.testing.assert_array_equal(got[x, i, 1].reshape(-1), self.tiles(tin, up[x, half][rows]))
                got = self.held(b + f"expert_out.{c}", H.TILES + tout, FX // 2, M, X).reshape(X, -1)
                for x in (0, 7, X - 1):
                    np.testing.assert_array_equal(got[x], self.tiles(tout, down[x][:, cols]))

    def test_the_shared_expert_is_laid_out_the_same_way(self):
        gate, up, down = (self.source(f"blk.1.ffn_{k}_shexp.weight") for k in ("gate", "up", "down"))
        got = self.held("blk.1.shared_in", H.TILES + F.Q8_0, E, 2 * FX).reshape(FX // 16, 2, -1)
        for i in (0, FX // 16 - 1):
            for k, w in enumerate((gate, up)):
                np.testing.assert_array_equal(got[i, k], self.tiles(F.Q8_0, w[16 * i:16 * i + 16]))
        for c in range(2):
            np.testing.assert_array_equal(self.held(f"blk.1.shared_out.{c}", H.TILES + F.Q8_0, FX // 2, E), self.tiles(F.Q8_0, down[:, c:c + 1]))

    def test_matrices_shared_by_rows_are_whole(self):
        for l, heads in enumerate(HEADS):
            b = f"blk.{l}."
            for to, name in (("q_b", "attn_q_b"), ("attn_gate", "attn_gate")):
                ty, shape, x = self.fx.t[b + name + ".weight"]
                np.testing.assert_array_equal(self.held(b + to, H.TILES + ty, *shape), self.tiles(ty, x))
            ty, _, x = self.fx.t[b + "attn_output.weight"]
            for c in range(2):
                got = self.held(b + f"attn_out.{c}", H.TILES + ty, heads * VD // 2, E)
                np.testing.assert_array_equal(got, self.tiles(ty, np.split(x, 2, axis=1)[c]))
            for to, name, cols, rows in (("q_a", "attn_q_a", E, QA), ("kv_a", "attn_kv_a_mqa", E, KV + R), ("k_b", "attn_k_b", D - R, heads * KV),
                                         ("v_b", "attn_v_b", KV, heads * VD)):
                np.testing.assert_array_equal(self.held(b + to, H.UNITS, cols, rows).view("<u2"),
                                              U.pack_bf16(self.source(b + name + ".weight").reshape(rows, cols)).reshape(-1))
        np.testing.assert_array_equal(self.held("output", H.TILES + F.IQ3_S, E, V), self.tiles(F.IQ3_S, self.source("output.weight")))

    def test_matrices_shared_by_columns_have_a_half_a_card(self):
        for to, name, cols in (("blk.0.ffn_down", "blk.0.ffn_down", FF), ("blk.2.routed_up", "blk.2.ffn_routed_up", M)):
            for c, part in enumerate(np.split(self.source(name + ".weight"), 2, axis=1)):
                np.testing.assert_array_equal(self.held(f"{to}.{c}", H.UNITS, cols // 2, E).view("<u2"), U.pack_bf16(np.ascontiguousarray(part)).reshape(-1))
        kv = self.source("blk.1.engram_kv.weight").reshape(5, E, COLS * T)
        for c, part in enumerate(np.split(kv, 2, axis=1)):
            want = U.pack_bf16(np.ascontiguousarray(part).reshape(5 * E // 2, COLS * T)).reshape(-1)
            np.testing.assert_array_equal(self.held(f"blk.1.engram_kv.{c}", H.UNITS, COLS * T, 5 * E // 2).view("<u2"), want)

    def test_the_router_keeps_its_values_as_bf16(self):
        bits = self.source("blk.2.ffn_gate_inp.weight").view(np.uint32) >> 16
        np.testing.assert_array_equal(self.held("blk.2.router", H.UNITS, E, X).view("<u2"), U.pack_bf16(bits.astype("<u2")).reshape(-1))

    def test_whole_tensors_are_copied(self):
        for to, name in (("token_embd", "token_embd.weight"), ("output_norm", "output_norm.weight"), ("output_hc_fn", "output_hc_fn.weight"),
                         ("blk.2.hc_ffn_fn", "blk.2.hc_ffn_fn.weight"), ("blk.0.sinks", "blk.0.attn_sinks.weight"), ("blk.1.router_bias", "blk.1.exp_probs_b.bias"),
                         ("blk.1.engram_row_norm", "blk.1.engram_lookup_norm.weight"), ("blk.0.index_place", "blk.0.indexer_compressor_ape.weight"),
                         ("blk.0.index_weight", "blk.0.indexer.proj.weight"), ("blk.2.attn_post_norm", "blk.2.post_attention_norm.weight")):
            ty, shape, x = self.fx.t[name]
            self.assertEqual(self.held(to, ty, *shape).tobytes(), x.tobytes())

    def test_the_token_map_is_a_tensor(self):
        ids = self.held("engram_tokens", H.I32, V).view("<i4")
        self.assertEqual(ids.tolist(), self.fx.kv[H.TOKEN_MAP])
        self.assertNotIn(H.TOKEN_MAP, self.meta["gguf_kv"])

    def test_every_bit_of_the_file_has_one_place(self):
        weights = 4 * V + sum(x.nbytes for _, _, x in self.fx.t.values()) - 2 * sum(self.source(f"blk.{l}.ffn_gate_inp.weight").size for l in (1, 2))
        self.assertEqual(sum(t["bytes"] for n, t in self.meta["tensors"].items() if not n.startswith("draft.")), weights)

    def blocks(self, name: str) -> np.ndarray:
        """A drafter's matrix as blocks of 256 columns, from a plain reading of quantize_row_q8_0_ref."""
        x = self.fx.draft[name + ".weight"][2]
        v = (x.astype(np.uint32) << 16).view(np.float32).reshape(-1, 32)
        out = b""
        for row in v:
            d = np.float32(max(abs(float(e)) for e in row)) / np.float32(127)
            y = [float(np.float32(e * (np.float32(1) / d))) for e in row]
            out += np.float16(d).tobytes() + bytes((int(e + 0.5) if e >= 0 else -int(-e + 0.5)) & 255 for e in y)
        return np.frombuffer(out, np.uint8).reshape(-1, x.shape[-1] // 32, 34)

    def test_the_drafter_has_the_blocks_of_llama_cpp(self):
        def whole(name):
            b = self.blocks(name)
            return b.reshape(len(b), -1, 272)
        Q, b = H.TILES + F.Q8_0, "draft.blk.0."
        for to, name, cols, rows in ((b + "q_b", "blk.0.attn_q_b", QA, HEADS[1] * D), (b + "attn_gate", "blk.0.attn_gate", E, HEADS[1] * VD), ("draft.fuse", "dfly_fusion_eh", 2 * E, E)):
            np.testing.assert_array_equal(self.held(to, Q, cols, rows), self.tiles(F.Q8_0, whole(name)))
        gate, up = whole("blk.0.ffn_gate"), whole("blk.0.ffn_up")
        got = self.held(b + "ffn_in", Q, E, 2 * DRAFT_FF).reshape(DRAFT_FF // 16, 2, -1)
        for i in (0, 9, DRAFT_FF // 16 - 1):
            for k, w in enumerate((gate, up)):
                np.testing.assert_array_equal(got[i, k], self.tiles(F.Q8_0, w[16 * i:16 * i + 16]))
        for c in range(2):
            np.testing.assert_array_equal(self.held(b + f"ffn_out.{c}", Q, DRAFT_FF // 2, E), self.tiles(F.Q8_0, whole("blk.0.ffn_down")[:, c:c + 1]))
            down = np.split(self.fx.draft["dfly_correction_down.weight"][2], 2, axis=1)[c]
            np.testing.assert_array_equal(self.held(f"draft.correct_down.{c}", H.UNITS, E // 2, RANK).view("<u2"), U.pack_bf16(np.ascontiguousarray(down)).reshape(-1))
        gate, up = whole("dfly_correction_gate"), whole("dfly_correction_up")
        for i, to in enumerate(("draft.correct_state", "draft.correct_token")):
            got = self.held(to, Q, E, 2 * E).reshape(E // 16, 2, -1)
            for t in (0, 5):
                np.testing.assert_array_equal(got[t, 1], self.tiles(F.Q8_0, up[16 * t:16 * t + 16, i:i + 1]))
                np.testing.assert_array_equal(got[t, 0], self.tiles(F.Q8_0, gate[16 * t:16 * t + 16, i:i + 1]))

    def test_a_tile_of_the_correction_has_32_tokens(self):
        rows = self.blocks("dfly_correction_out")          # [tokens][4 blocks of 32 columns]
        got = self.held("draft.correct_out", H.TILES + F.Q8_0, RANK, V).reshape(V // 32, -1)
        for t in range(V // 32):
            two = np.concatenate([rows[32 * t:32 * t + 16], rows[32 * t + 16:32 * t + 32]], axis=1).reshape(16, 1, 272)
            np.testing.assert_array_equal(got[t], self.tiles(F.Q8_0, two))

    def test_the_drafter_settings_and_what_is_copied(self):
        for to, name in (("draft.fuse_gate.2", "dfly_fusion_gate2.weight"), ("draft.confidence_bias", "dfly_confidence.bias"), ("draft.blk.0.sinks", "blk.0.attn_sinks.weight"),
                         ("draft.correct_token_norm", "dfly_correction_enorm.weight")):
            ty, shape, x = self.fx.draft[name]
            self.assertEqual(self.held(to, ty, *shape).tobytes(), x.tobytes())
        np.testing.assert_array_equal(self.held("draft.blk.0.kv_a", H.UNITS, E, KV + R).view("<u2"), U.pack_bf16(self.fx.draft["blk.0.attn_kv_a_mqa.weight"][2]).reshape(-1))
        kv = self.meta["gguf_kv"]
        self.assertEqual((kv[H.DRAFT + ".mask_token_id"], kv[H.DRAFT + ".target_kv_layers"], kv["general.architecture"]), (9, [1], "hy_v4_flash"))

    def test_a_drafter_of_another_model_is_refused(self):
        try:
            for message, change in {"another form": {"schema_version": 1}, "attention.q_lora_rank": {"attention.q_lora_rank": 512},
                                    "choose positions": {"target_kv_layers": [2], "target_index_layers": [2]}}.items():
                self.fx.write_drafter(**change)
                self.refused(message, "--drafter", str(self.fx.drafter))
        finally:
            self.fx.write_drafter()

    def test_the_settings_and_the_sources(self):
        kv, A = self.meta["gguf_kv"], "hy_v4_flash."
        self.assertEqual((kv["general.name"], kv["general.sampling.temp"], kv[A + "attention.head_count"], kv["tokenizer.chat_template"]), ("A name", 0.5, HEADS, TEMPLATE))
        self.assertEqual(self.meta["license"]["name"], "a-license")
        self.assertEqual(self.meta["checkpoint"]["types"], {"attn_gate": ["Q4_K", "IQ4_XS", "IQ4_XS"], "attn_out": ["Q4_K"] * 3, "expert_in": ["Q1_0", "IQ2_XXS"],
                                                            "expert_out": ["IQ2_S", "Q1_0"]})
        self.assertEqual([s["sha256"] for s in self.meta["sources"]], [l.split()[0] for l in self.fx.sums.read_text().splitlines()])
        self.assertEqual(self.pack.read("vision/mmproj"), self.fx.mmproj.read_bytes())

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
        bad.write_text("0" * 64 + f"  {self.fx.gguf.name}\n")
        self.refused("SHA-256", "--sums", str(bad))

    def test_another_model_is_refused(self):
        try:
            self.fx.write_config(self.fx.config | {"text_config": self.fx.config["text_config"] | {"q_lora_rank": 512}})
            self.refused("q_lora_rank")
        finally:
            self.fx.write_config(self.fx.config)

    def test_weights_that_the_pack_cannot_hold_are_refused(self):
        ty, shape, x = self.fx.t["blk.1.ffn_gate_inp.weight"]
        finer = x.copy()
        finer[3, 3] = np.float32(1.0000001)
        changes = {"BF16 does not hold": {"blk.1.ffn_gate_inp.weight": (ty, shape, finer)}, "has no place": {"blk.1.more.weight": (H.F32, [4], np.zeros(4, np.float32))},
                   "two types": {"blk.1.ffn_up_exps.weight": self.fx.t["blk.2.ffn_up_exps.weight"]}}
        try:
            for message, change in changes.items():
                self.fx.write(change)
                self.refused(message)
        finally:
            self.fx.write()


if __name__ == "__main__":
    unittest.main()
