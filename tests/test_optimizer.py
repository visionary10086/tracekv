"""Exercise the complete adaptive loop with deterministic experiment artifacts."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from app.provenance import read_json
from tools.optimize import optimize
from tools.report import render
from tools.run_experiment import append_json, write_json


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = {"model_path": temp.name, "requests": 100}

    def fixture(self, out):
        (out / "report.html").write_text("<html>fixture</html>", encoding="utf-8")
        manifest = read_json(out / "manifest.json")
        blocks = manifest["config"]["cpu_kv_blocks"]
        manifest.update(status="completed", git_worktree_dirty=False)
        manifest.update({k: "fixture" for k in ("git_commit", "workload_sha256", "model_weights_digest",
                                                "config.json_sha256", "tokenizer_config.json_sha256")})
        write_json(out / "manifest.json", manifest)
        for i in range(manifest["config"]["requests"]):
            append_json(out / "requests.jsonl", {"request_id": i, "case_id": "c", "success": True, "output_text": "ok"})
        summary = {"client_ttft_ms_p95": {0: 100, 72: 70, 96: 90}[blocks], "failed_requests": 0,
                   "successful_requests": manifest["config"]["requests"], "slo": {"configured": False}}
        write_json(out / "request_summary.json", summary)
        patch = {} if blocks else {"policy": "cpu_lru", "cpu_kv_blocks": 72}
        write_json(out / "analysis.json", {"diagnosis": {"cross_layer": {"findings": []}},
                   "kv_monitoring": {"metrics": {"host_available_mb_min": {"value": 5000}},
                   "profile": {"thresholds": {"host_available_mb_for_offload": 4096, "host_available_mb_low": 1024}},
                   "next_detection": {"cache_config_patch": patch, "triggered_rules": ["cache_churn"] if blocks else []}}})

    def test_feedback_changes_budget_then_rolls_back_to_best(self):
        path = optimize(self.config, self.root, runner=self.fixture)
        result = read_json(path)
        report = render(path.parent).read_text(encoding="utf-8")
        self.assertIn("各轮首 token P95", report)
        self.assertIn("rollback", report)
        self.assertIn(result["runs"][0]["run_id"] + "/report.html", report)
        self.assertEqual([r["outcome"] for r in result["rounds"]], ["accept", "rollback"])
        self.assertEqual(result["best_config"]["cpu_kv_blocks"], 72)
        self.assertEqual(len(result["runs"]), 13)
        step = result["rounds"][1]
        self.assertIn(step["source_run_id"], [p["candidate"]["run_id"] for p in result["rounds"][0]["pairs"]])
        self.assertEqual(step["config_diff"], {"cpu_kv_blocks": {"baseline": 72, "candidate": 96}})
        for pair in step["pairs"]:
            for role in ("baseline", "candidate"):
                run = pair[role]
                folder = self.root / run["run_id"]
                self.assertEqual(hashlib.sha256((folder / "requests.jsonl").read_bytes()).hexdigest(),
                                 run["artifacts"]["requests.jsonl"]["sha256"])
                self.assertEqual(read_json(folder / "manifest.json")["optimization_id"], result["optimization_id"])

    def test_failure_preserves_previous_configuration_and_run_id(self):
        def fail(out):
            if read_json(out / "manifest.json")["config"]["cpu_kv_blocks"]:
                raise RuntimeError("worker failed")
            self.fixture(out)
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            optimize(self.config, self.root, runner=fail)
        state = read_json(next(self.root.glob(".optimizations/*/history.json")))
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["rounds"][0]["outcome"], "rollback")
        self.assertEqual(state["best_config"]["cpu_kv_blocks"], 0)
        self.assertTrue((self.root / state["runs"][-1]["run_id"] / "manifest.json").is_file())

    def test_small_experiment_does_not_promote_configuration(self):
        path = optimize(dict(self.config, requests=3), self.root, runner=self.fixture)
        state = read_json(path)
        self.assertEqual(state["rounds"][0]["outcome"], "inconclusive")
        self.assertEqual(state["best_config"]["policy"], "gpu_only")
