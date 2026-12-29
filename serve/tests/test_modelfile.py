"""--model FILE.granite: the config derived from the file, the tokenizer read in memory, the peer card, vision."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import modelfile
from serve.server import engine_args, gpus_in_play
from model_file import ModelFile, ModelWriter  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

META = {"name": "tiny-granite",
        "gguf_kv": {"general.sampling.temp": 0.699999988079071, "general.sampling.top_p": 0.8999999761581421,
                    "general.sampling.top_k": 20, "general.sampling.xtc_threshold": 0.1}}
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 20}
TOKENIZER = {"vocab.json": b'{"a": 0}', "merges.txt": b"a a", "token_type.json": b"[1]",
             "chat_template.jinja": b"{{ messages }}"}


class Tmp(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.dir = Path(self.td.name)
        patch = mock.patch.object(modelfile, "cache_root", lambda: self.dir / "cache")
        patch.start()
        self.addCleanup(patch.stop)
        self.engine_bin = self.dir / "bin" / "granite"
        self.engine_bin.parent.mkdir()
        self.engine_bin.write_text("")

    def build(self, vision=False, meta=META):
        path = self.dir / "tiny.granite"
        w = ModelWriter(str(path))
        w.add_bytes("meta", json.dumps(meta).encode())
        for n, b in TOKENIZER.items():
            w.add_bytes("tokenizer/" + n, b)
        if vision:
            w.add_bytes("vision/mmproj", b"MMPROJ" * 100)
            w.add_bytes("vision/text_vocab", b"VOCAB")
        w.close()
        return str(path)


class Derivation(Tmp):
    def test_config(self):
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["engine_bin"], str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(cfg["model_name"], "tiny-granite")
        self.assertEqual(cfg["sampling"], SAMPLING)
        self.assertTrue(cfg["log"].startswith(str(self.dir / "cache")))
        self.assertNotIn("vision", cfg)
        self.assertEqual(engine_args(cfg), cfg["args"])

    def test_cache_key_is_the_meta_hash(self):
        path = self.build()
        key = ModelFile(path).sections["meta"][2].hex()[:16]
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(Path(cfg["log"]), self.dir / "cache" / key / "engine.log")

    def test_a_basalt_pack_names_its_conversion(self):
        # upstream's pack is this container under the magic BASALTMF: refused, naming the script that converts it
        path = self.build()
        with open(path, "r+b") as f:
            f.write(b"BASALTMF")
        with self.assertRaisesRegex(ValueError, "a Basalt pack; convert it with tools/migrations/pack_to_granite.py"):
            modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))

    def test_conversation_dir_follows_the_budget(self):
        path = self.build()
        key = ModelFile(path).sections["meta"][2].hex()[:16]
        conv = str(self.dir / "cache" / key / "conversations")

        def args(*words):
            return modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(words)), str(self.engine_bin))["args"]
        self.assertEqual(args(), ["--model", path])
        self.assertEqual(args("--conversation-cache-disk-mib", "0"), ["--model", path, "--conversation-cache-disk-mib", "0"])
        self.assertEqual(args("--conversation-cache-dir", "/x"), ["--model", path, "--conversation-cache-dir", "/x"])
        self.assertEqual(args("--conversation-cache-disk-mib", "32768"),
                         ["--model", path, "--conversation-cache-disk-mib", "32768", "--conversation-cache-dir", conv])
        self.assertEqual(args("--conversation-cache-disk-mib", "5", "--conversation-cache-dir", "/x"),
                         ["--model", path, "--conversation-cache-disk-mib", "5", "--conversation-cache-dir", "/x"])

    def test_tokenizer_is_read_from_the_sections_and_nothing_is_written(self):
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["tokenizer"], TOKENIZER)
        self.assertEqual(list(Path(cfg["log"]).parent.iterdir()), [])

    def test_missing_tokenizer_and_bad_file(self):
        w = ModelWriter(str(self.dir / "bare.granite"))
        w.add_bytes("meta", b"{}")
        w.close()
        with self.assertRaises(ValueError):
            modelfile.model_config(modelfile.ModelSpec(str(self.dir / "bare.granite")), str(self.engine_bin))
        (self.dir / "junk").write_bytes(b"x" * 5000)
        with self.assertRaises(ValueError):
            modelfile.model_config(modelfile.ModelSpec(str(self.dir / "junk")), str(self.engine_bin))


class Gguf(Tmp):
    """A GGUF opened as it is: its metadata is the meta, its byte-level BPE tables the tokenizer files a pack carries."""

    def build_gguf(self, tokenizer=True, name="tiny.gguf"):
        w = GGUFWriter()
        w.add("general.architecture", "inkling2_loop")
        w.add("general.name", "tiny-gguf")
        w.add("general.sampling.temp", 0.699999988079071, "f32")
        w.add("general.sampling.top_k", 20, "i32")
        if tokenizer:
            w.add("tokenizer.ggml.model", "gpt2")
            w.add("tokenizer.ggml.pre", "inkling2")
            w.add("tokenizer.ggml.tokens", ["a", "b", "ab", "<|end|>"])
            w.add("tokenizer.ggml.merges", ["a b"])
            w.add("tokenizer.ggml.token_type", [1, 1, 1, 3])
            w.add("tokenizer.ggml.eos_token_id", 3, "u32")
            w.add("tokenizer.chat_template", "{{ messages }}")
        w.add_f32("t", __import__("numpy").zeros(8))
        return str(w.write(self.dir / name))

    def test_config(self):
        path = self.build_gguf()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(cfg["model_name"], "tiny-gguf")
        self.assertEqual(cfg["arch"], "inkling2_loop")
        self.assertEqual(cfg["sampling"], {"temperature": 0.7, "top_k": 20})
        tok = cfg["tokenizer"]
        self.assertEqual(json.loads(tok["vocab.json"]), {"a": 0, "b": 1, "ab": 2, "<|end|>": 3})
        self.assertEqual(tok["merges.txt"], b"a b")
        self.assertEqual(json.loads(tok["token_type.json"]), [1, 1, 1, 3])
        self.assertEqual(json.loads(tok["tokenizer.json"])["pre"], "inkling2")
        self.assertEqual(tok["chat_template.jinja"], b"{{ messages }}")

    def test_cache_key_is_the_header_hash(self):
        # the metadata and the tensor directory name the model; the tensor data is not read
        import hashlib
        from gguf_reader import GGUFFile
        path = self.build_gguf()
        head = Path(path).read_bytes()[:GGUFFile(Path(path)).data_start]
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(Path(cfg["log"]), self.dir / "cache" / hashlib.sha256(head).hexdigest()[:16] / "engine.log")

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "does not carry a tokenizer"):
            modelfile.model_config(modelfile.ModelSpec(self.build_gguf(tokenizer=False)), str(self.engine_bin))
        cut = self.dir / "cut.gguf"
        cut.write_bytes(Path(self.build_gguf()).read_bytes()[:60])
        with self.assertRaisesRegex(ValueError, "cut.gguf"):
            modelfile.model_config(modelfile.ModelSpec(str(cut)), str(self.engine_bin))
        with self.assertRaisesRegex(ValueError, "--mmproj FILE gives one"):
            modelfile.model_config(modelfile.ModelSpec(self.build_gguf(), vision="dynamic"), str(self.engine_bin))

    def test_the_projector_from_mmproj(self):
        path = self.build_gguf()
        spec = modelfile.ModelSpec(path, vision="dynamic", engine_words=("--mmproj", "/m/mmproj-BF16.gguf"))
        cfg = modelfile.model_config(spec, str(self.engine_bin))
        self.assertEqual(cfg["args"][-3:], ["--mmproj", "/m/mmproj-BF16.gguf", "--vision"])
        self.assertEqual(cfg["vision"]["mode"], "dynamic")


class Peer(Tmp):
    def test_no_gpu_flag_is_added(self):
        # the engine picks each card's role from --gpu, which the server passes after resolving it
        path = self.build()
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(gpus_in_play(cfg, cfg["args"]), [0])

    def test_vision_tells_the_engine(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "granite-vision").write_text("")
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision=True), str(self.engine_bin))
        self.assertIn("vision", cfg)
        self.assertIn("--vision-external", cfg["args"])     # the sidecar's embeddings; the engine encodes nothing
        self.assertNotIn("--vision", cfg["args"])

    def test_a_spec_alias_names_the_model(self):
        cfg = modelfile.model_config(modelfile.ModelSpec(self.build(), alias="mine"), str(self.engine_bin))
        self.assertEqual(cfg["model_name"], "mine")

    def test_engine_words_follow_the_model_as_given(self):
        path = self.build()
        args = modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(["--spec", "0", "--mtp-max-t", "4", "--peer-exclusive"])), str(self.engine_bin))["args"]
        self.assertEqual(args, ["--model", path, "--spec", "0", "--mtp-max-t", "4", "--peer-exclusive"])
        args = modelfile.model_config(modelfile.ModelSpec(path, engine_words=tuple(["--control-vector-layer-range", "4", "44"])), str(self.engine_bin))["args"]
        self.assertEqual(args, ["--model", path, "--control-vector-layer-range", "4", "44"])

    def test_plain_pack_gives_only_the_model(self):
        path = self.build()
        self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))["args"], ["--model", path])

    def test_engine_args_in_an_old_pack_are_ignored(self):
        path = self.build(meta={**META, "engine_args": ["--spec", "7", "--kv", "int8"]})
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path])
        self.assertEqual(cfg["sampling"], SAMPLING)


class Vision(Tmp):
    def test_sidecar_beside_the_engine_bin_opens_the_model_file(self):
        path = self.build(vision=True)
        side = self.engine_bin.parent / "granite-vision"
        side.write_text("")
        v = modelfile.model_config(modelfile.ModelSpec(path, vision=True), str(self.engine_bin))["vision"]
        self.assertEqual(v["vision_bin"], str(side.resolve()))
        self.assertEqual(v["model"], path)                  # the sidecar reads vision/mmproj in place
        self.assertEqual(list((self.dir / "cache").glob("*/*")), [])

    def test_off_by_default(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "granite-vision").write_text("")
        cfg = modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("--vision-external", cfg["args"])

    def test_gpu_or_cpu_encoder(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "granite-vision").write_text("")
        self.assertTrue(modelfile.model_config(modelfile.ModelSpec(path, vision="1"), str(self.engine_bin))["vision"]["gpu"])
        self.assertFalse(modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(self.engine_bin))["vision"]["gpu"])

    def test_modes_name_the_encoder(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "granite-vision").write_text("")
        for mode, name in (("1", "1"), ("0", "0"), ("cpu", "cpu")):
            self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path, vision=mode), str(self.engine_bin))["vision"]["mode"], name)

    def arch_meta(self, arch, **kv):
        return {**META, "gguf_kv": {**META["gguf_kv"], "general.architecture": arch, **kv}}

    def test_dynamic_has_the_engine_open_the_projector_and_needs_no_sidecar(self):
        path = self.build(vision=True, meta=self.arch_meta("inkling2"))   # no granite-vision next to the engine
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path, "--vision"])
        self.assertNotIn("--vision", modelfile.model_config(modelfile.ModelSpec(path), str(self.engine_bin))["args"])
        with self.assertRaisesRegex(ValueError, "--vision dynamic, not 1"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="1"), str(self.engine_bin))

    def test_an_encoder_in_the_pack_needs_no_projector_section(self):
        # NemoChonk's Pixtral weights are in the pack itself: its vision block count stands for vision/mmproj
        path = self.build(meta=self.arch_meta("mistral5", **{"mistral5.vision.block_count": 30}))
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path, "--vision"])
        self.assertEqual(cfg["vision"], {"mode": "dynamic", "gpu": True})
        with self.assertRaisesRegex(ValueError, "--vision dynamic, not cpu"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(self.engine_bin))
        path = self.build(meta=self.arch_meta("mistral5"))              # a text-only pack: the projector file gives one
        with self.assertRaisesRegex(ValueError, r"no image encoder \(vision/mmproj\): --mmproj FILE gives one"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        spec = modelfile.ModelSpec(path, vision="dynamic", engine_words=("--mmproj", "/m/pixtral.gguf"))
        self.assertEqual(modelfile.model_config(spec, str(self.engine_bin))["args"][-1], "--vision")

    def test_dynamic_or_the_sidecar_where_it_reads_the_projector(self):
        # Qwen4 encodes in the engine or in granite-vision, from the same vision/mmproj
        (self.engine_bin.parent / "granite-vision").write_text("")
        path = self.build(vision=True, meta=self.arch_meta("qwen4exp"))
        cfg = modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        self.assertEqual(cfg["args"], ["--model", path, "--vision"])
        self.assertEqual(cfg["vision"], {"mode": "dynamic", "gpu": True})
        self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(self.engine_bin))["args"],
                         ["--model", path, "--vision-external"])
        path = self.build(meta=self.arch_meta("qwen4exp"))              # no projector anywhere
        with self.assertRaisesRegex(ValueError, "--mmproj FILE gives one"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))

    def test_an_encoder_only_in_the_engine_takes_dynamic_alone(self):
        # Muse Glimmer's tower is Meta's mmproj (or a vision/mmproj section), which only its engine encoder reads
        (self.engine_bin.parent / "granite-vision").write_text("")
        path = self.build(meta=self.arch_meta("muse_glimmer"))          # the pack: text weights only
        with self.assertRaisesRegex(ValueError, "no image encoder .*--mmproj FILE gives one"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))
        words = ("--mmproj", "/m/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
        self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic", engine_words=words),
                                                str(self.engine_bin))["args"], ["--model", path, *words, "--vision"])
        for mode in ("cpu", "0"):
            with self.assertRaisesRegex(ValueError, f"--vision dynamic, not {mode}"):
                modelfile.model_config(modelfile.ModelSpec(path, vision=mode, engine_words=words), str(self.engine_bin))
        path = self.build(vision=True, meta=self.arch_meta("muse_glimmer"))   # a section of the same projector
        self.assertEqual(modelfile.model_config(modelfile.ModelSpec(path, vision="dynamic"), str(self.engine_bin))["args"],
                         ["--model", path, "--vision"])

    def test_error_when_the_sidecar_is_missing(self):
        path = self.build(vision=True)
        with self.assertRaisesRegex(ValueError, "granite-vision"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="1"), str(self.engine_bin))

    def test_error_when_the_model_has_no_projector(self):
        path = self.build(vision=False)
        (self.engine_bin.parent / "granite-vision").write_text("")
        with self.assertRaisesRegex(ValueError, "projector"):
            modelfile.model_config(modelfile.ModelSpec(path, vision="cpu"), str(self.engine_bin))


class Cli(Tmp):
    def run_main(self, *argv):
        from serve import server
        with mock.patch.object(sys, "argv", ["server", *argv]), mock.patch.object(server, "Server") as srv:
            srv.side_effect = RuntimeError("stop")
            with self.assertRaises((SystemExit, RuntimeError)) as cm:
                server.main()
        return cm.exception

    def test_model_needs_an_engine_binary_and_a_valid_gpu(self):
        path = self.build()
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            e = self.run_main("--model", path)
        self.assertEqual(getattr(e, "code", None), 2)
        self.assertIn("engine binary", err.getvalue())
        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            e = self.run_main("--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "x")
        self.assertEqual(getattr(e, "code", None), 2)

    def test_an_edit_that_switches_serves_one_request_at_a_time(self):
        base = ["--model", self.build(), "--engine-bin", str(self.engine_bin), "--gpu", "0", "--edit-when"]
        for when, parallel, refused in (("refusal", "2", True), ("never", "2", True), ("always", "2", False), ("refusal", "1", False)):
            err = io.StringIO()
            with self.subTest((when, parallel)), mock.patch("sys.stderr", err):
                self.run_main(*base, when, "--parallel", parallel)
                self.assertEqual(f"--edit-when {when} needs --parallel 1" in err.getvalue(), refused)

    def test_vision_flags_reach_model_config(self):
        path = self.build(vision=True)
        base = ["--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "0"]
        for flags, want in (([], False), (["--vision", "1"], "1"),
                            (["--vision", "dynamic"], "dynamic"), (["--vision", "cpu"], "cpu"), (["--vision", "off"], False)):
            with mock.patch.object(modelfile, "model_config", side_effect=ValueError("stop")) as mc, \
                    mock.patch("sys.stderr", io.StringIO()):
                self.run_main(*base, *flags)
            self.assertEqual(mc.call_args.args[0].vision, want, flags)

    def test_vision_without_sidecar_is_a_startup_error(self):
        path = self.build(vision=True)
        err = io.StringIO()
        with mock.patch("serve.server.gpu_card_name", return_value="GeForce RTX 4090"), mock.patch("sys.stderr", err):
            e = self.run_main("--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "0", "--vision", "1")
        self.assertEqual(getattr(e, "code", None), 2)
        self.assertIn("granite-vision", err.getvalue())

    def test_vision_numbered_card_needs_only_to_exist(self):
        path = self.build(vision=True)
        (self.engine_bin.parent / "granite-vision").write_text("")
        base = ["--model", path, "--engine-bin", str(self.engine_bin), "--gpu", "0"]

        def plan(engine_bin, path, value, words):        # the engine's own choice for --gpu 0
            return {"devices": [0], "cards": [{"smi": 0}], "notes": [], "warning": None}
        def name(index):                                 # nvidia-smi knows card 9 (an older card), not card 8
            return None if index == 8 else "GeForce RTX 3070"
        with mock.patch("serve.server.model_plan", side_effect=plan), \
                mock.patch("serve.server.gpu_card_name", side_effect=name):
            e = self.run_main(*base, "--vision", "9")   # a non-Blackwell card gets through to the Server
        self.assertIsInstance(e, RuntimeError)
        with mock.patch("serve.server.model_plan", side_effect=plan), \
                mock.patch("serve.server.gpu_card_name", side_effect=name), \
                mock.patch("sys.stderr", io.StringIO()) as err:
            e = self.run_main(*base, "--vision", "8")   # only a card that is not there fails at startup
        self.assertEqual(getattr(e, "code", None), 2)
        self.assertIn("vision: GPU 8 is not found by nvidia-smi", err.getvalue())


if __name__ == "__main__":
    unittest.main()
