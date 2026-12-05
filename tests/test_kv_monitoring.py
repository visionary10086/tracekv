"""Monitoring semantics and normal report/API entry points use synthetic fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.jobs import Jobs
from contracts.monitoring import MonitoringProfile
from policy.monitoring import combine, evaluate
from tools.run_experiment import analyze, validate_config, write_json


class MonitoringTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "run_id": "monitor-test", "status": "completed", "measurement_seconds": 10,
            "measurement_started_at_utc": "2026-12-04T00:00:00Z",
            "measurement_finished_at_utc": "2026-12-04T00:00:10Z",
            "clock_anchor": {"wall_ns": 1796342400000000000, "monotonic_ns": 0},
            "config": {"policy": "gpu_only", "cpu_kv_blocks": 0, "gpu_kv_blocks": 64,
                       "requests": 100, "sample_interval_ms": 1000, "trace_profile": "sampling"},
        }
        self.rows = [self.sample(index, index * 100, 0, .95) for index in range(4)]

    def sample(self, seconds, queries, hits, usage, source="vllm"):
        return {
            "run_id": self.manifest["run_id"], "timestamp": f"2026-12-04T00:00:{seconds:02d}Z",
            "window_ms": 1000,
            "sources": {"kv": source, "system": "proc"},
            "gpu": {},
            "kv": {"usage_ratio": usage, "prefix_hit_ratio": None, "waiting_requests": 1,
                   "counters": {"prefix_cache_queries_total": queries, "prefix_cache_hits_total": hits,
                                "external_prefix_cache_hits_total": 0}},
            "system": {"mem_available_mb": 8000},
        }

    def evaluate(self, rows=None, transfers=None, occupancy=None, profile=None):
        return evaluate(self.manifest, self.rows if rows is None else rows,
                        transfers or [], occupancy or [], [], profile)

    def finding(self, result, rule):
        return next(item for item in result["findings"] if item["id"] == rule)

    def test_weighted_hit_rate_and_budget_preserving_proposal(self):
        self.rows[1]["kv"]["counters"].update(prefix_cache_queries_total=10, prefix_cache_hits_total=10)
        self.rows[2]["kv"]["counters"].update(prefix_cache_queries_total=200, prefix_cache_hits_total=10)
        self.rows[3]["kv"]["counters"].update(prefix_cache_queries_total=300, prefix_cache_hits_total=10)
        result = self.evaluate()
        self.assertAlmostEqual(result["metrics"]["prefix_hit_ratio"]["value"], 10 / 300)
        self.assertEqual(self.finding(result, "capacity_pressure")["status"], "triggered")
        candidate = result["next_detection"]["config"]
        self.assertEqual(candidate["policy"], "cpu_lru")
        self.assertEqual(candidate["gpu_kv_blocks"], 64)
        self.assertEqual(self.manifest["config"]["policy"], "gpu_only")

    def test_missing_reset_synthetic_and_multiengine_are_not_healthy_data(self):
        self.assertTrue(all(item["status"] == "insufficient_data" for item in self.evaluate([])["findings"]))
        rows = [self.sample(0, 1000, 900, .1), self.sample(1, 10, 1, .1)]
        result = self.evaluate(rows)
        self.assertIsNone(result["metrics"]["prefix_hit_ratio"]["value"])
        self.assertEqual(result["data_quality"]["invalid_counter_intervals"], 1)
        rows[0]["synthetic"] = True
        rows[1]["sources"]["kv"] = "mock"
        self.assertIsNone(self.evaluate(rows)["metrics"]["kv_usage_peak"]["value"])
        for row in self.rows:
            row["kv"]["metric_labels"] = [
                {"name": "prefix_cache_queries_total", "labels": {"engine": str(index)}}
                for index in (0, 1)
            ]
        self.assertIsNone(self.evaluate()["metrics"]["prefix_hit_ratio"]["value"])

    def test_warmup_and_short_windows_do_not_trigger_prefix_rule(self):
        result = self.evaluate([self.sample(1, 0, 0, .1), self.sample(2, 10, 0, .1)])
        self.assertEqual(self.finding(result, "prefix_reuse")["status"], "insufficient_data")
        self.rows[0]["timestamp"] = "2026-12-03T23:59:59Z"
        self.rows[0]["kv"]["counters"]["prefix_cache_queries_total"] = 99999
        result = self.evaluate()
        self.assertEqual(result["metrics"]["prefix_queries"]["value"], 200)
        self.assertEqual(result["data_quality"]["excluded_samples"], 1)
        self.manifest.pop("measurement_started_at_utc")
        self.assertFalse(self.evaluate()["data_quality"]["measurement_window_known"])
        self.assertIsNone(self.evaluate()["metrics"]["kv_usage_peak"]["value"])

    def test_custom_rules_combine_missing_evidence_with_three_valued_logic(self):
        profile = {
            "enabled": ["capacity_pressure", "offload_cost"],
            "custom_rules": [{"id": "queued", "name": "排队", "conditions": [
                {"metric": "waiting_requests_peak", "op": "ge", "threshold": 1, "min_observations": 2}
            ]}],
            "combinations": [
                {"id": "both", "name": "联合", "mode": "all", "rules": ["capacity_pressure", "offload_cost"]},
                {"id": "either", "name": "任一", "mode": "any", "rules": ["queued", "offload_cost"]},
            ],
        }
        result = self.evaluate(profile=profile)
        self.assertEqual(self.finding(result, "both")["status"], "insufficient_data")
        self.assertEqual(self.finding(result, "either")["status"], "triggered")
        self.assertEqual(combine(["clear", "insufficient_data"], "all"), "clear")
        self.assertEqual(combine(["clear", "insufficient_data"], "any"), "insufficient_data")

    def test_profiles_reject_cycles_unknown_metrics_and_nonfinite_thresholds(self):
        for profile in (
            {"enabled": ["missing"]},
            {"custom_rules": [{"id": "capacity_pressure", "name": "重复", "conditions": [
                {"metric": "kv_usage_peak", "op": "ge", "threshold": .1}]}]},
            {"combinations": [{"id": "loop", "name": "循环", "rules": ["loop", "prefix_reuse"]}]},
            {"thresholds": {"gpu_pressure_ratio": float("nan")}},
            {"thresholds": {"host_available_mb_low": 8192}},
            {"custom_rules": [{"id": "arbitrary", "name": "非法", "conditions": [
                {"metric": "__import__", "op": "ge", "threshold": 1}]}]},
        ):
            with self.subTest(profile=profile), self.assertRaises(ValidationError):
                MonitoringProfile.model_validate(profile)

    def test_completed_unique_jobs_occupancy_and_low_memory_override(self):
        self.manifest["config"].update(policy="cpu_lru", cpu_kv_blocks=72)
        jobs = [{"job_id": index, "submitted_ns": (index + 1) * 1000000000,
                 "direction": "cpu_to_gpu", "elapsed_ms": 25 + index, "status": "completed"}
                for index in range(3)]
        jobs += [dict(jobs[0]), dict(jobs[0], job_id=99, status="submitted")]
        occupancy = [{"monotonic_ns": 1000000000, "capacity_blocks": 72,
                      "occupied_blocks": 72, "evicted_blocks": 5}]
        result = self.evaluate(transfers=jobs, occupancy=occupancy)
        self.assertEqual(result["metrics"]["reload_jobs"]["value"], 3)
        self.assertEqual(result["data_quality"]["duplicate_jobs"], 1)
        self.assertEqual(self.finding(result, "offload_cost")["status"], "triggered")
        self.assertEqual(self.finding(result, "cache_churn")["status"], "triggered")
        self.assertEqual(result["next_detection"]["config"]["policy"], "gpu_only")
        self.rows[-1]["system"]["mem_available_mb"] = 500
        self.assertEqual(self.finding(self.evaluate(), "host_memory")["status"], "triggered")

    def test_low_memory_blocks_custom_offload_request_even_if_guard_disabled(self):
        for row in self.rows:
            row["system"]["mem_available_mb"] = 500
        result = self.evaluate(profile={"enabled": ["capacity_pressure"]})
        self.assertEqual(result["next_detection"]["config"]["policy"], "gpu_only")

    def test_gap_and_duplicate_timestamps_break_pressure_streak(self):
        rows = [self.sample(0, 0, 0, .95), self.sample(6, 10, 0, .95)]
        self.assertEqual(self.finding(self.evaluate(rows), "capacity_pressure")["status"], "clear")
        rows = [self.sample(0, 0, 0, .95), self.sample(0, 100, 0, .95)]
        self.assertEqual(self.evaluate(rows)["metrics"]["prefix_queries"]["value"], None)

    def test_cpu_hits_prevent_false_low_reuse_churn(self):
        self.manifest["config"].update(policy="cpu_lru", cpu_kv_blocks=72)
        for index, row in enumerate(self.rows):
            row["kv"]["counters"]["external_prefix_cache_hits_total"] = index * 90
        occupancy = [{"monotonic_ns": 1000000000, "capacity_blocks": 72,
                      "occupied_blocks": 72, "evicted_blocks": 5}]
        result = self.evaluate(occupancy=occupancy)
        self.assertEqual(result["metrics"]["prefix_hit_ratio"]["value"], 0)
        self.assertEqual(result["metrics"]["total_hit_ratio"]["value"], .9)
        self.assertEqual(self.finding(result, "cache_churn")["status"], "clear")

    def test_api_reanalysis_report_and_next_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / self.manifest["run_id"]
            out.mkdir()
            write_json(out / "manifest.json", self.manifest)
            (out / "snapshots.jsonl").write_text("\n".join(json.dumps(row) for row in self.rows))
            with patch("app.main.jobs", Jobs(directory)):
                client = TestClient(app)
                catalog = client.get("/api/v1/monitoring/strategies")
                self.assertEqual(catalog.status_code, 200)
                self.assertIn("cachegen", catalog.json()["papers"])
                profile = {"enabled": ["capacity_pressure"]}
                response = client.post(f"/api/v1/runs/{out.name}/analyze", json=profile)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(len(response.json()["kv_monitoring"]["findings"]), 1)
                report = client.get(f"/api/v1/runs/{out.name}/files/report.md")
                self.assertIn("KV Cache 监测策略", report.text)
                artifact = client.get(f"/api/v1/runs/{out.name}/files/next_detection.json")
                self.assertEqual(artifact.status_code, 200)
                config = artifact.json()
                config["model_path"] = directory
                self.assertEqual(validate_config(config)["monitoring_profile"]["enabled"], ["capacity_pressure"])
                self.assertEqual(analyze(out)["kv_monitoring"]["profile"]["enabled"], ["capacity_pressure"])
                invalid = client.post(f"/api/v1/runs/{out.name}/analyze", json={"enabled": ["unknown"]})
                self.assertEqual(invalid.status_code, 422)
                self.manifest["status"] = "running"
                write_json(out / "manifest.json", self.manifest)
                self.assertEqual(client.post(f"/api/v1/runs/{out.name}/analyze", json=profile).status_code, 409)

    def test_recorded_real_request_evidence_replays(self):
        path = Path(__file__).resolve().parents[1] / "evidence/20261204-kv-monitoring.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        inputs = saved["replay_inputs"]
        replayed = evaluate(
            saved["manifest"], inputs["snapshots"], inputs["transfers"],
            inputs["occupancy"], inputs["requests"], saved["monitoring"]["profile"],
        )
        self.assertEqual(replayed, saved["monitoring"])
        self.assertEqual(saved["request_summary"]["successful_requests"], 30)
        self.assertEqual(self.finding(replayed, "cache_churn")["status"], "clear")


if __name__ == "__main__":
    unittest.main()
