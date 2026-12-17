"""Boundary behavior shared by CLI, API and offline analysis."""
import io
import json
import os
from contextlib import redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, mock_open

from fastapi.testclient import TestClient
from app import main
from app.jobs import Jobs
from collector.aggregator import build_unified_snapshot
from collector.correlator import generate_aligned_snapshots
from contracts.monitoring import DetectorRule
from engine.vllm_adapter import VllmAdapter, parse_metrics
from policy.detectors import evaluate_series
from policy.optimization import propose, evaluate_pairs
from policy.replacement import ReplacementPolicy
from tools import cli, serve_platform, sched_experiment
from tools.run_experiment import validate_config


class AuditBoundaries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)
        self.enterContext(patch.object(main, "jobs", Jobs(self.root)))
        self.rule = dict(id="r", name="n", algorithm="sma", series="kv_usage", threshold=.5)

    def test_short_window_defaults_only(self):
        self.assertEqual(DetectorRule(**self.rule, window=5).warmup, 5)
        with self.assertRaises(ValueError):
            DetectorRule(**self.rule, window=5, warmup=6)

    def test_invalid_samples_reset_and_serialize(self):
        points = [dict(timestamp=i, value=x) for i, x in enumerate([None, float("nan"), float("inf"), True])]
        result = evaluate_series(DetectorRule(**self.rule), points, 2)
        self.assertEqual(result["state_resets"], 4)
        json.dumps(result, allow_nan=False)

    def test_empty_inputs(self):
        self.assertEqual(evaluate_pairs([], 5), ("inconclusive", "insufficient_paired_repeats", []))
        self.assertEqual(propose({}, {}, []), (None, "no_cpu_budgets"))

    def test_memory_reclaim_has_distinct_reason(self):
        analysis = {"kv_monitoring": {"next_detection": {"cache_config_patch": {}}},
                    "diagnosis": {"cross_layer": {"findings": [{"category": "memory_reclaim"}]}}}
        self.assertEqual(propose({}, analysis, [72]), (None, "reduce_cpu_kv_blocks_or_disable_offload"))

    def test_clock_empty_slot(self):
        policy = ReplacementPolicy("clock")
        policy.insert("a")
        policy.insert("b")
        policy.remove("a")
        self.assertEqual(policy.victims({None, "b"}, 1), ["b"])

    def test_offline_docs(self):
        page = self.client.get("/docs")
        self.assertEqual(page.status_code, 200)
        self.assertNotRegex(page.text, r"https?://")
        self.assertIn("/api/v1/optimizations", page.text)

    def test_invalid_manifest(self):
        run = self.root / "broken"
        run.mkdir()
        (run / "manifest.json").write_text('{"status":"failed"}')
        self.assertEqual(self.client.get("/api/v1/runs/broken/history").status_code, 422)
        self.assertEqual(self.client.post("/api/v1/runs/broken/analyze").status_code, 422)
        self.assertEqual(self.client.post("/api/v1/runs/absent/analyze").status_code, 404)

    def test_terminal_resume_and_artifact_headers(self):
        folder = self.root / ".optimizations" / "opt-done"
        folder.mkdir(parents=True)
        (folder / "history.json").write_text(json.dumps(dict(optimization_id="opt-done", status="completed",
                                                             best_config={"model_path": "/missing"}, rounds=[], runs=[])))
        url = "/api/v1/optimizations/opt-done"
        self.assertEqual(self.client.post(url + "/resume").status_code, 409)
        self.assertEqual(self.client.get(url + "/files/history.json").status_code, 200)
        self.assertEqual(self.client.get(url + "/files/other.json").status_code, 404)
        run = self.root / "example"
        run.mkdir()
        for base, path in [(url, folder), ("/api/v1/runs/example", run)]:
            (path / "report.html").write_text("example")
            page = base + "/files/report.html"
            response = self.client.get(page)
            self.assertEqual(response.text, "example")
            self.assertNotIn("attachment", response.headers.get("content-disposition", ""))
            self.assertIn("attachment", self.client.get(page + "?download=1").headers["content-disposition"])

    def test_invalid_preset(self):
        for cfg in [{"run_config": {"requests": 0}}, {"comparison_config": {"repetitions": -1}},
                    {"comparison_config": []}, {"run_config": {"policy": []}}]:
            body = {"run_config": {}, **cfg}
            self.assertEqual(self.client.put("/api/v1/launch-preset", json=body).status_code, 422)
        self.assertFalse((self.root / ".launch_preset.json").exists())

    def test_config_respects_model_root(self):
        model = self.root / "qwen2.5-0.5b-instruct"
        model.mkdir()
        config = json.loads(Path("configs/algorithm-comparison.json").read_text())
        with patch.dict(os.environ, TRACEKV_MODEL_ROOT=str(self.root)):
            self.assertEqual(validate_config(config["base_config"])["model_path"], str(model))

    def test_serve_arguments(self):
        with patch("sys.argv", ["serve", "--host", "127.0.0.2", "--results-dir", str(self.root)]), \
                patch.object(serve_platform, "serve") as serve:
            serve_platform.main()
        serve.assert_called_once_with(host="127.0.0.2", results_dir=self.root, port=8010)

    def test_nonpositive_limit(self):
        for name in ("runs", "comparisons"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.build_parser().parse_args([name, "--limit", "0"])

    def test_stat_with_spaces(self):
        data = "33 (a ) b) S " + "0 " * 10 + "12 15 0"
        with patch("builtins.open", mock_open(read_data=data)):
            self.assertEqual(sched_experiment._get_cpu_ticks(33), 27)

    def test_unknown_loss(self):
        row = build_unified_snapshot(run_id="test", sched_summary={"event_count": 1},
                                     system_metrics={"source": "proc"}, gpu_metrics={"source": "unavailable"})
        self.assertIsNone(row["sched"]["dropped_count"])

    def test_light_profile_without_expanded_probes(self):
        summary = self.root / "summary.json"
        summary.write_text(json.dumps(dict(start_wall_ns=1000000000, start_monotonic_ns=1, probe_set="light")))
        events = self.root / "events.jsonl"
        events.write_text(json.dumps(dict(metric="runnable_wait", timestamp_ns=1000, tid=4, value=10000)))
        row = generate_aligned_snapshots("test", events, summary)[0]
        self.assertIsNone(row.get("memory_stalls", {}).get("direct_reclaim_stall_ms"))
        self.assertIsNone(row.get("synchronization", {}).get("blocked_count"))

    def test_label_changes_and_resets(self):
        adapter = VllmAdapter(timeout=.25)
        def read(label, queries, hits):
            body = (f'vllm:prefix_cache_queries_total{{engine="{label}"}} {queries} 100\n'
                    f'vllm:prefix_cache_hits_total{{engine="{label}"}} {hits} 100\n')
            with patch("urllib.request.urlopen") as call:
                call.return_value.__enter__.return_value.read.return_value = body.encode()
                result = adapter.sample()
                call.assert_called_once_with(adapter.url, timeout=.25)
                return result["prefix_hit_ratio"]
        self.assertIsNone(read("a", 10, 4))
        self.assertIsNone(read("b", 20, 6))
        self.assertEqual(read("b", 30, 11), .5)
        self.assertIsNone(read("b", 1, 1))
        self.assertEqual(adapter.last_deltas, {})
        self.assertEqual(parse_metrics("vllm:metric2_total 3 100\nvllm:x ."), {"metric2_total": 3})
