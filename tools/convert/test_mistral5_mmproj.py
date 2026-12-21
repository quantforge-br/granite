"""Tests for mistral5_mmproj.py: a tiny pack's encoder written as llama.cpp's pixtral projector and read back.

    python3 -m unittest discover -s tools/convert -p 'test_*.py'"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mistral5_mmproj as M  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelWriter  # noqa: E402

W, F, E, L, P, HEADS, VOCAB, BRK = 8, 12, 16, 2, 14, 2, 20, 12


def pack_tensors(rng):
    """The pack's v.* tensors and token embedding: name -> (type, GGUF shape, bytes)."""
    def bf16(*shape):
        return "BF16", list(reversed(shape)), rng.integers(0, 1 << 16, int(np.prod(shape)), dtype="<u2").tobytes()

    def f32(n):
        return "F32", [n], rng.standard_normal(n).astype("<f4").tobytes()

    t = {"token_embd": bf16(VOCAB, E), "v.patch_embd": bf16(W, 3, P, P), "v.ln_pre": f32(W), "v.pre_proj_norm": f32(W),
         "v.merger": bf16(W, 4 * W), "v.adapter_in": bf16(E, W), "v.adapter_out": bf16(E, E)}
    for i in range(L):
        b = f"v.blk.{i}."
        t |= {b + "attn_qkv": bf16(3 * W, W), b + "attn_out": bf16(W, W), b + "ffn_gate_up": bf16(2 * F, W),
              b + "ffn_down": bf16(W, F), b + "attn_norm": f32(W), b + "ffn_norm": f32(W)}
    return t


def write_pack(path, t):
    w = ModelWriter(str(path))
    offsets = w.add_parts("gguf", [d for _, _, d in t.values()])
    table = {n: {"type": ty, "type_id": 30 if ty == "BF16" else 0, "shape": sh, "bytes": len(d), "offset": o}
             for (n, (ty, sh, d)), o in zip(t.items(), offsets)}
    kv = {"mistral5.embedding_length": E, "mistral5.attention.layer_norm_rms_epsilon": 1e-5}
    kv |= {"mistral5.vision." + k: v for k, v in {
        "block_count": L, "embedding_length": W, "feed_forward_length": F, "head_count": HEADS, "patch_size": P,
        "image_size": 1540, "spatial_merge_size": 2, "rope.freq_base": 10000.0, "image_token_id": 10,
        "image_break_token_id": BRK, "image_end_token_id": 13}.items()}
    meta = {"format": "granite", "version": 2, "arch": "mistral5", "name": "tiny", "gguf_kv": kv, "tensors": table,
            "params": {"norm_eps": 1e-5}}
    w.add_bytes("meta", json.dumps(meta).encode())
    w.close()


def widen(raw):
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")


class Mmproj(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        self.t = pack_tensors(np.random.default_rng(3))
        write_pack(d / "tiny.granite", self.t)
        self.out = d / "mmproj.gguf"
        M.convert(d / "tiny.granite", self.out)
        self.g = GGUFFile(self.out)
        self.by = {x.name: x for x in self.g.tensors}

    def tearDown(self):
        self.dir.cleanup()

    def data(self, name):
        x = self.by[name]
        with self.out.open("rb") as f:
            f.seek(self.g.data_start + x.offset)
            return f.read(x.expected_bytes())

    def test_names_types_and_metadata_are_llama_cpp_pixtral(self):
        want = {"v.patch_embd.weight": ("F32", [P, P, 3, W]), "v.pre_ln.weight": ("F32", [W]),
                "mm.input_norm.weight": ("F32", [W]), "mm.patch_merger.weight": ("F32", [4 * W, W]),
                "mm.1.weight": ("BF16", [W, E]), "mm.2.weight": ("BF16", [E, E]), "v.token_embd.img_break": ("F32", [E])}
        for i in range(L):
            b = f"v.blk.{i}."
            want |= {b + n + ".weight": ("BF16", s) for n, s in (("attn_q", [W, W]), ("attn_k", [W, W]), ("attn_v", [W, W]),
                                                                 ("attn_out", [W, W]), ("ffn_gate", [W, F]),
                                                                 ("ffn_up", [W, F]), ("ffn_down", [F, W]))}
            want |= {b + "ln1.weight": ("F32", [W]), b + "ln2.weight": ("F32", [W])}
        self.assertEqual({n: (x.type_name, x.shape) for n, x in self.by.items()}, want)
        md = self.g.metadata
        self.assertEqual((md["general.architecture"], md["clip.projector_type"], md["clip.use_silu"]), ("clip", "pixtral", True))
        self.assertEqual((md["clip.vision.embedding_length"], md["clip.vision.feed_forward_length"], md["clip.vision.block_count"],
                          md["clip.vision.attention.head_count"], md["clip.vision.patch_size"], md["clip.vision.projection_dim"],
                          md["clip.vision.spatial_merge_size"], md["clip.vision.preproc_image_size"]),
                         (W, F, L, HEADS, P, E, 2, 1540))
        self.assertEqual(md["clip.vision.image_mean"], list(np.float32(M.MEAN)))

    def test_fused_matrices_round_trip_and_q_k_keep_the_release_rows(self):
        for i in range(L):
            b = f"v.blk.{i}."
            qkv, gu = self.t[b + "attn_qkv"][2], self.t[b + "ffn_gate_up"][2]
            # the engine's staging joins them back: q|k|v and gate|up exactly as the pack fuses them
            self.assertEqual(self.data(b + "attn_q.weight") + self.data(b + "attn_k.weight") + self.data(b + "attn_v.weight"), qkv)
            self.assertEqual(self.data(b + "ffn_gate.weight") + self.data(b + "ffn_up.weight"), gu)
            # llama.cpp's q from a Hugging Face checkpoint: HF's rotate-half permutation of the release's rows, then
            # LlamaModel.permute; it lands on the release's rows, the ones written here
            q = np.frombuffer(qkv[:W * W * 2], "<u2").reshape(W, W)
            hf = q.reshape(HEADS, W // HEADS // 2, 2, W).transpose(0, 2, 1, 3).reshape(W, W)
            llama = hf.reshape(HEADS, 2, W // HEADS // 2, W).swapaxes(1, 2).reshape(W, W)
            self.assertEqual(llama.tobytes(), self.data(b + "attn_q.weight"))
            self.assertEqual(self.data(b + "ln1.weight"), self.t[b + "attn_norm"][2])

    def test_widened_tensors_are_exact(self):
        for gname, pname in (("v.patch_embd.weight", "v.patch_embd"), ("mm.patch_merger.weight", "v.merger")):
            got = np.frombuffer(self.data(gname), "<f4")
            np.testing.assert_array_equal(got, widen(self.t[pname][2]))
            self.assertEqual((got.view("<u4") >> 16).astype("<u2").tobytes(), self.t[pname][2])
        row = self.t["token_embd"][2][BRK * E * 2:(BRK + 1) * E * 2]
        np.testing.assert_array_equal(np.frombuffer(self.data("v.token_embd.img_break"), "<f4"), widen(row))


if __name__ == "__main__":
    unittest.main()
