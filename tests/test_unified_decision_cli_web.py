"""Tests for unified strategy decision records across CLI, Web backend, and reports."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.comparisons import Comparisons, summarize_comparison
from app.jobs import Jobs
from app.main import app
from app.recommendations import register, resolve
from tools import cli
from tools.run_experiment import analyze, append_json, validate_config, write_json

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "contracts/sample_snapshot.json").read_text(encoding="utf-8"))


class UnifiedDecisionCliWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.jobs = Jobs(self.root)
        self.comparisons = Comparisons(self.jobs)
        self.p_jobs = patch("app.main.jobs", self.jobs)
        self.p_cmp = patch("app.main.comparisons", self.comparisons)
        self.p_jobs.start()
        self.p_cmp.start()
        self.addCleanup(self.p_jobs.stop)
        self.addCleanup(self.p_cmp.stop)
        self.client = TestClient(app)

    def _make_run(
        self,
        run_id: str,
        policy: str = "gpu_only",
        cpu_blocks: int = 0,
        e2e_ms: float = 100.0,
        ttft_ms: float = 20.0,
        tok_s: float = 50.0,
        requests: int = 6,
        recommendation: dict | None = None,
        cpu_psi: float = 1.0,
    ) -> Path:
        out = self.root / run_id
        out.mkdir(parents=True, exist_ok=True)
        cfg = validate_config({
            "model_path": str(self.root),
            "workload_path": str(ROOT / "workloads/smoke.jsonl"),
            "policy": policy,
            "cpu_kv_blocks": cpu_blocks,
            "gpu_kv_blocks": 64,
            "requests": requests,
            "sample_interval_ms": 1000,
        })
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "phase": "finished",
            "created_at_utc": "2026-12-06T00:00:00Z",
            "finished_at_utc": "2026-12-06T00:00:10Z",
            "measurement_started_at_utc": "2026-12-06T00:00:01Z",
            "measurement_finished_at_utc": "2026-12-06T00:00:09Z",
            "measurement_seconds": 8.0,
            "config": cfg,
            "recorded_requests": requests,
            "recommendation": recommendation,
            "git_commit": "abc123",
            "git_worktree_dirty": False,
            "workload_sha256": "w1",
            "config.json_sha256": "c1",
            "tokenizer_config.json_sha256": "t1",
            "model_weights_digest": "m1",
            "sources": {"system": {"status": "ok"}, "gpu": {"status": "ok"}, "kv": {"status": "ok"}},
        }
        write_json(out / "manifest.json", manifest)
        snap = dict(SAMPLE)
        snap["run_id"] = run_id
        snap["timestamp"] = "2026-12-06T00:00:05Z"
        snap["system"] = {"mem_available_mb": 8192.0, "disk_read_p95_ms": None, "disk_read_bytes_per_s": None, "psi": {"psi_cpu_some_avg10": cpu_psi}}
        snap["gpu"] = {"memory_used_mb": 1000.0, "utilization_pct": 25.0}
        snap["kv"] = {"usage_ratio": 0.9, "prefix_hit_ratio": 0.25, "running_requests": 1}
        snap["sources"] = {"system": "proc", "gpu": "nvidia-smi", "kv": "vllm"}
        append_json(out / "snapshots.jsonl", snap)
        for i in range(requests):
            append_json(out / "requests.jsonl", {
                "run_id": run_id,
                "request_id": i,
                "case_id": f"c{i % 2}",
                "started_at_utc": "2026-12-06T00:00:02Z",
                "finished_at_utc": "2026-12-06T00:00:03Z",
                "success": True,
                "ttft_ms": ttft_ms,
                "e2e_ms": e2e_ms,
                "completion_tokens": 16,
                "output_text": "same",
            })
        analyze(out)
        # Ensure output throughput is deterministic for delta tests
        req_sum = json.loads((out / "request_summary.json").read_text(encoding="utf-8"))
        req_sum["successful_output_tokens_per_second"] = tok_s
        write_json(out / "request_summary.json", req_sum)
        return out

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = cli.main(["--results-dir", str(self.root), *argv])
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_single_source_decision_shared_by_cli_web_and_report(self):
        base_dir = self._make_run("run-base", policy="gpu_only", cpu_blocks=0, e2e_ms=100.0, ttft_ms=20.0, tok_s=50.0)
        base_snap = json.loads((base_dir / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()[0])

        eval_resp = self.client.post("/api/v1/strategies/evaluate", json={
            "interface_version": "1.0",
            "snapshot": base_snap,
            "current_config": {"policy": "gpu_only", "gpu_kv_blocks": 64, "cpu_kv_blocks": 0},
        })
        self.assertEqual(eval_resp.status_code, 200)
        advice = eval_resp.json()
        self.assertTrue(advice["source_run_verified"])
        self.assertEqual(advice["config_patch"], {"policy": "cpu_lru", "gpu_kv_blocks": 64, "cpu_kv_blocks": 72})

        rec_resp = self.client.get(f"/api/v1/recommendations/{advice['recommendation_id']}")
        self.assertEqual(rec_resp.status_code, 200)
        self.assertEqual(rec_resp.json()["decision_record"]["strategy_name"], "CPU LRU")

        rec_record = resolve(self.jobs, advice["recommendation_id"], {"policy": "cpu_lru", "gpu_kv_blocks": 64, "cpu_kv_blocks": 72})
        cand_dir = self._make_run(
            "run-cand",
            policy="cpu_lru",
            cpu_blocks=72,
            e2e_ms=80.0,
            ttft_ms=15.0,
            tok_s=62.5,
            recommendation=rec_record,
        )

        # Read the exact same decision_record via disk, Web API, CLI, and report.md
        disk_record = json.loads((cand_dir / "decision_record.json").read_text(encoding="utf-8"))
        web_run = self.client.get("/api/v1/runs/run-cand").json()
        web_decision = self.client.get("/api/v1/runs/run-cand/decision").json()
        file_decision = self.client.get("/api/v1/runs/run-cand/files/decision_record.json").json()
        code, cli_json_out, _ = self._run_cli(["show", "--run-id", "run-cand", "--json"])
        self.assertEqual(code, 0)
        cli_record = json.loads(cli_json_out)

        self.assertEqual(web_run["decision_record"], disk_record)
        self.assertEqual(web_decision, disk_record)
        self.assertEqual(file_decision, disk_record)
        self.assertEqual(cli_record, disk_record)

        self.assertEqual(disk_record["strategy_name"], "CPU LRU")
        diffs = {row["field"]: row for row in disk_record["config_diff"] if row["changed"]}
        self.assertEqual(diffs["policy"]["baseline"], "gpu_only")
        self.assertEqual(diffs["policy"]["current"], "cpu_lru")
        self.assertEqual(diffs["cpu_kv_blocks"]["current"], 72)
        metrics = {row["metric"]: row for row in disk_record["metric_changes"]}
        self.assertAlmostEqual(metrics["client_e2e_ms_p95"]["delta"], -20.0)
        self.assertAlmostEqual(metrics["client_e2e_ms_p95"]["relative_change_pct"], -20.0)
        self.assertEqual(disk_record["final_decision"]["decision"], "insufficient_data")

        report_md = (cand_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("统一策略决策记录", report_md)
        self.assertIn("CPU LRU", report_md)
        self.assertIn("decision_record.json", report_md)
        self.assertIn("-20.00%", report_md)

    def test_cpu_contention_diagnosis_defers_cache_tuning(self):
        run_dir = self._make_run("run-cpu-cont", policy="gpu_only", cpu_blocks=0, cpu_psi=40.0)
        snap = json.loads((run_dir / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()[0])
        diag = json.loads((run_dir / "bottleneck_diagnosis.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["primary_bottleneck"], "HOST_SCHEDULING_CONTENTION")

        disk_record = json.loads((run_dir / "decision_record.json").read_text(encoding="utf-8"))
        self.assertEqual(disk_record["final_decision"]["decision"], "defer_for_cpu_contention")
        self.assertIn("暂缓调整缓存", disk_record["final_decision"]["label"])

        resp = self.client.post("/api/v1/strategies/evaluate", json={
            "interface_version": "1.0",
            "snapshot": snap,
            "current_config": {"policy": "gpu_only", "gpu_kv_blocks": 64, "cpu_kv_blocks": 0},
            "diagnosis": diag,
        })
        self.assertEqual(resp.status_code, 200)
        advice = resp.json()
        self.assertEqual(advice["strategy_id"], "gpu_only")
        self.assertIn("DEFER_CACHE_TUNING", advice["reason_codes"])
        self.assertIn("暂缓调整缓存", advice["reason"])

    def test_comparison_decision_record_and_cli_commands(self):
        cmp_dir = self.root / ".comparisons" / "cmp-unified"
        cmp_dir.mkdir(parents=True)
        members = []
        for policy, cpu_blocks, e2e in (("gpu_only", 0, 100.0), ("cpu_lru", 72, 75.0)):
            for rep in range(1, 4):
                rid = f"{policy}-r{rep}"
                self._make_run(rid, policy=policy, cpu_blocks=cpu_blocks, e2e_ms=e2e, requests=100)
                members.append({"repeat": rep, "policy": policy, "trace_profile": "sampling", "status": "completed", "run_id": rid})
        cmp_manifest = {
            "comparison_id": "cmp-unified",
            "status": "completed",
            "created_at_utc": "2026-12-06T00:00:00Z",
            "finished_at_utc": "2026-12-06T00:05:00Z",
            "config": {
                "base_config": {"gpu_kv_blocks": 64, "requests": 100, "concurrency": 1},
                "policies": ["gpu_only", "cpu_lru"],
                "trace_profiles": ["sampling"],
                "repetitions": 3,
                "cpu_kv_blocks": 72,
                "order_seed": 42,
                "effect_threshold_pct": 5,
            },
            "members": members,
        }
        write_json(cmp_dir / "manifest.json", cmp_manifest)
        summarize_comparison(cmp_dir, self.root)

        disk_record = json.loads((cmp_dir / "decision_record.json").read_text(encoding="utf-8"))
        self.assertEqual(disk_record["final_decision"]["decision"], "adopt_candidate")
        self.assertEqual(disk_record["strategy_name"], "CPU LRU")
        web_cmp = self.client.get("/api/v1/comparisons/cmp-unified").json()
        web_dec = self.client.get("/api/v1/comparisons/cmp-unified/decision").json()
        dl_dec = self.client.get("/api/v1/comparisons/cmp-unified/files/decision_record.json")
        self.assertEqual(dl_dec.status_code, 200)
        self.assertEqual(web_cmp["decision_record"], disk_record)
        self.assertEqual(web_dec, disk_record)

        # CLI subcommands share the exact same store and output
        code, runs_out, _ = self._run_cli(["runs", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(runs_out)["runs"]), 6)

        code, cmps_out, _ = self._run_cli(["comparisons"])
        self.assertEqual(code, 0)
        self.assertIn("cmp-unified", cmps_out)

        code, show_cmp_json, _ = self._run_cli(["show", "--comparison-id", "cmp-unified", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(show_cmp_json), disk_record)

        code, eval_out, _ = self._run_cli(["evaluate", "--run-id", "gpu_only-r1", "--json"])
        self.assertEqual(code, 0)
        eval_payload = json.loads(eval_out)
        rec_id = eval_payload["advice"]["recommendation_id"]
        code, show_rec_out, _ = self._run_cli(["show", "--recommendation-id", rec_id])
        self.assertEqual(code, 0)
        self.assertIn("CPU LRU", show_rec_out)

        code, analyze_out, _ = self._run_cli(["analyze", "--run-id", "gpu_only-r1", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(analyze_out)["run_id"], "gpu_only-r1")

        code, _, err_out = self._run_cli(["show", "--run-id", "does-not-exist"])
        self.assertEqual(code, 2)
        self.assertIn("Error:", err_out)

    def test_web_pages_include_decision_containers(self):
        monitor_html = self.client.get("/monitor").text
        self.assertIn('id="home-launch-btn"', monitor_html)
        self.assertIn('id="loop-flow"', monitor_html)
        self.assertIn('id="home-delta-strip"', monitor_html)
        self.assertIn('id="home-history-details"', monitor_html)
        self.assertIn('id="decision-panel"', self.client.get("/runs").text)
        exp_html = self.client.get("/experiments").text
        self.assertIn('id="advice-preview"', exp_html)
        self.assertIn('id="save-preset-btn"', exp_html)
        report_html = self.client.get("/report").text
        self.assertIn('id="loop-flow"', report_html)
        self.assertIn('id="rpt-issues"', report_html)
        self.assertIn('id="report-chart"', report_html)
        self.assertIn('id="trend-chart"', report_html)
        self.assertIn('id="trend-tooltip"', report_html)

    def test_launch_preset_roundtrip(self):
        default = self.client.get("/api/v1/launch-preset")
        self.assertEqual(default.status_code, 200)
        self.assertEqual(default.json()["mode"], "fixed_comparison")
        updated = self.client.put("/api/v1/launch-preset", json={
            "mode": "long_auto_loop",
            "run_config": {"policy": "cpu_lru", "requests": 12},
            "comparison_config": {"repetitions": 6, "cpu_kv_blocks": 72},
        })
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(self.client.get("/api/v1/launch-preset").json()["mode"], "long_auto_loop")
        self.assertEqual(self.client.put("/api/v1/launch-preset", json={"mode": "bad"}).status_code, 422)

    def test_report_view_filters_only_issues_and_basic_data(self):
        self._make_run("run-clean", policy="gpu_only", cpu_blocks=0, e2e_ms=90.0, ttft_ms=15.0, tok_s=55.0, cpu_psi=1.0)
        clean_view = self.client.get("/api/v1/runs/run-clean/report-view")
        self.assertEqual(clean_view.status_code, 200)
        c_data = clean_view.json()
        self.assertEqual(c_data["basic"]["strategy_name"], "GPU-only")
        self.assertEqual(c_data["basic"]["e2e_p95_ms"], 90.0)
        self.assertIn("GPU-only", c_data["basic"]["process_trace"])
        # Normal / clear KV rules and NO_RULE_TRIGGERED diagnosis must not clutter issues
        issue_sources = [item["source"] for item in c_data["issues"]]
        self.assertNotIn("diagnosis", issue_sources)
        self.assertLessEqual(sum(1 for item in c_data["issues"] if "证据不足" in item["title"]), 1)
        self.assertTrue(all("clear" not in item["title"] for item in c_data["issues"]))
        self.assertEqual(c_data["loop_stages"]["report"]["status"], "ready")

        # High CPU PSI + failed request must appear in issues
        bad_dir = self._make_run("run-bad", policy="gpu_only", cpu_blocks=0, e2e_ms=150.0, cpu_psi=45.0)
        req_sum = json.loads((bad_dir / "request_summary.json").read_text(encoding="utf-8"))
        req_sum["failed_requests"] = 2
        write_json(bad_dir / "request_summary.json", req_sum)
        bad_view = self.client.get("/api/v1/runs/run-bad/report-view").json()
        bad_sources = {item["source"] for item in bad_view["issues"]}
        self.assertIn("requests", bad_sources)
        self.assertIn("diagnosis", bad_sources)
        self.assertEqual(bad_view["loop_stages"]["diagnose"]["status"], "alert")
        self.assertEqual(bad_view["loop_stages"]["evaluate"]["status"], "insufficient_data")

    def test_comparison_report_view_endpoint(self):
        cmp_dir = self.root / ".comparisons" / "cmp-view"
        cmp_dir.mkdir(parents=True)
        members = []
        for policy, cpu_blocks, e2e in (("gpu_only", 0, 100.0), ("cpu_lru", 72, 70.0)):
            for rep in range(1, 4):
                rid = f"v-{policy}-r{rep}"
                self._make_run(rid, policy=policy, cpu_blocks=cpu_blocks, e2e_ms=e2e, requests=100)
                members.append({"repeat": rep, "policy": policy, "trace_profile": "sampling", "status": "completed", "run_id": rid})
        write_json(cmp_dir / "manifest.json", {
            "comparison_id": "cmp-view",
            "status": "completed",
            "created_at_utc": "2026-12-06T00:00:00Z",
            "finished_at_utc": "2026-12-06T00:05:00Z",
            "config": {
                "base_config": {"gpu_kv_blocks": 64, "requests": 100, "concurrency": 1},
                "policies": ["gpu_only", "cpu_lru"],
                "trace_profiles": ["sampling"],
                "repetitions": 3,
                "cpu_kv_blocks": 72,
                "order_seed": 42,
                "effect_threshold_pct": 5,
            },
            "members": members,
        })
        summarize_comparison(cmp_dir, self.root)
        resp = self.client.get("/api/v1/comparisons/cmp-view/report-view")
        self.assertEqual(resp.status_code, 200)
        view = resp.json()
        self.assertEqual(view["kind"], "comparison")
        self.assertEqual(view["basic"]["strategy_name"], "CPU LRU")
        self.assertEqual(view["loop_stages"]["evaluate"]["status"], "accept")
        self.assertEqual(view["issues"], [])

    def test_runtime_report_view_and_recent_trend_scoring(self):
        self._make_run("20261206T000100Z-gpu-only-1", policy="gpu_only", cpu_blocks=0, e2e_ms=100.0, ttft_ms=20.0, tok_s=50.0)
        self._make_run("20261206T000200Z-cpu-lru-2", policy="cpu_lru", cpu_blocks=72, e2e_ms=80.0, ttft_ms=16.0, tok_s=62.5)
        trend_resp = self.client.get("/api/v1/reports/trend?limit=10")
        self.assertEqual(trend_resp.status_code, 200)
        trend = trend_resp.json()
        self.assertEqual(trend["count"], 2)
        self.assertEqual(trend["baseline_run_id"], "20261206T000100Z-gpu-only-1")
        self.assertEqual(trend["best_run_id"], "20261206T000200Z-cpu-lru-2")
        self.assertEqual(trend["items"][0]["composite_score"], 100.0)
        self.assertGreater(trend["items"][1]["composite_score"], 120.0)
        self.assertGreater(trend["latest_vs_baseline_pct"], 20.0)

        # Active running run exposes phase-level running stages
        live_dir = self.root / "20261206T000300Z-gpu-only-live"
        live_dir.mkdir()
        write_json(live_dir / "manifest.json", {
            "schema_version": 1,
            "run_id": live_dir.name,
            "status": "running",
            "phase": "measuring",
            "recorded_requests": 4,
            "created_at_utc": "2026-12-06T00:03:00Z",
            "config": validate_config({"model_path": str(self.root), "workload_path": str(ROOT / "workloads/smoke.jsonl"), "requests": 10}),
            "sources": {"system": {"status": "ok"}, "gpu": {"status": "ok"}, "kv": {"status": "ok"}},
        })
        live_view = self.client.get(f"/api/v1/runs/{live_dir.name}/report-view").json()
        self.assertEqual(live_view["loop_stages"]["collect"]["status"], "running")
        self.assertEqual(live_view["loop_stages"]["controller"]["status"], "running")
        self.assertEqual(live_view["loop_stages"]["evaluate"]["status"], "pending")
        self.assertEqual(live_view["basic"]["final_decision"]["next_action"], "wait_completion")

        # Active running comparison works even before summary.json exists
        cmp_live = self.root / ".comparisons" / "cmp-live"
        cmp_live.mkdir(parents=True)
        write_json(cmp_live / "manifest.json", {
            "comparison_id": "cmp-live",
            "status": "running",
            "created_at_utc": "2026-12-06T00:04:00Z",
            "config": {"base_config": {"gpu_kv_blocks": 64}, "policies": ["gpu_only", "cpu_lru"], "trace_profiles": ["sampling"], "repetitions": 3, "cpu_kv_blocks": 72},
            "members": [{"repeat": 1, "policy": "gpu_only", "trace_profile": "sampling", "status": "running", "run_id": live_dir.name}],
        })
        cmp_live_resp = self.client.get("/api/v1/comparisons/cmp-live/report-view")
        self.assertEqual(cmp_live_resp.status_code, 200)
        self.assertEqual(cmp_live_resp.json()["loop_stages"]["controller"]["status"], "running")


if __name__ == "__main__":
    unittest.main()
