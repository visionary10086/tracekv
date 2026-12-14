"""Regression tests for local GGUF discovery and single-run routing."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

from app.comparisons import validate_request
from app.decisions import extract_effective_params
from app.jobs import Jobs
from app.optimization import Controller, Options
from engine.llamacpp import LlamaCppAdapter, launch_command
from tools.run_experiment import validate_config


class GgufTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.models = self.root / "models"
        self.hf = self.models / "qwen"
        self.hf.mkdir(parents=True)
        (self.hf / "config.json").write_text("{}")
        self.file = self.models / "gemma" / "gemma-4-E4B.gguf"
        self.file.parent.mkdir()
        self.file.write_bytes(b"GGUF")
        self.cfg = {"model_path": str(self.file)}

    def test_discover_and_allow_only_configured_models(self):
        loose = self.models / "other.GGUF"
        loose.write_bytes(b"GGUF")
        (self.models / "bad.gguf").write_bytes(b"html")
        outside = self.root / "outside.gguf"
        outside.write_bytes(b"GGUF")
        jobs = Jobs(self.root)
        with patch.object(jobs, "model_roots", return_value=[self.models, self.models]):
            self.assertEqual(jobs.models(), [str(self.hf), str(loose), str(self.file)])
            jobs.validate_paths(validate_config(self.cfg))
            with self.assertRaises(ValueError):
                jobs.validate_paths(validate_config({"model_path": str(outside)}))

    def test_routing_and_revalidation(self):
        cfg = validate_config(self.cfg)
        self.assertEqual(cfg["backend"], "llama_cpp")
        self.assertEqual(validate_config(cfg), cfg)
        self.assertNotIn("gpu_kv_blocks", extract_effective_params(cfg))
        self.assertEqual(validate_config({"model_path": str(self.hf)})["backend"], "vllm")
        for override in (dict(backend="vllm"), dict(policy="cpu_lru", cpu_kv_blocks=4),
                         dict(gpu_policy="gpu_lfu"), dict(batch_invariant=True)):
            with self.subTest(override), self.assertRaises(ValueError):
                validate_config(dict(self.cfg, **override))
        self.file.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            validate_config(self.cfg)

    def test_reject_vllm_only_workflows(self):
        with self.assertRaisesRegex(ValueError, "GGUF"):
            validate_request({"base_config": self.cfg})
        with self.assertRaisesRegex(ValueError, "GGUF"):
            Controller(self.root).start(self.cfg, Options())

    def test_command_budgets_each_slot(self):
        cfg = validate_config(dict(self.cfg, concurrency=2, max_model_len=512))
        with patch.dict("os.environ", TRACEKV_LLAMA_SERVER=sys.executable):
            cmd = launch_command(cfg, "127.0.0.1", {})
        self.assertEqual(cmd[cmd.index("--ctx-size") + 1], "1024")
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "2")
        self.assertIn(str(self.file), cmd)
        self.assertNotIn("--gpu-policy", cmd)

    def test_native_metrics_do_not_invent_vllm_ratios(self):
        adapter = LlamaCppAdapter("http://localhost/metrics")
        samples = [BytesIO(b"llamacpp:requests_processing 1\nllamacpp:tokens_total 4"),
                   BytesIO(b"llamacpp:requests_processing 0\nllamacpp:tokens_total 7")]
        with patch("urllib.request.urlopen", side_effect=samples):
            first = adapter.sample()
            adapter.sample()
        self.assertEqual(first["running_requests"], 1)
        self.assertIsNone(first["usage_ratio"])
        self.assertIsNone(first["prefix_hit_ratio"])
        self.assertEqual(adapter.last_deltas, {"tokens_total": 3})
