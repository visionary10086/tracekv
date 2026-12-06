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

    def test_backend_optimization_enhancements(self):
        # 1. keep_baseline loop_stages + compare_to=prev
        self._make_run("20261206T000100Z-gpu-only-1", policy="gpu_only", cpu_blocks=0, e2e_ms=100.0, ttft_ms=20.0, tok_s=50.0)
        self._make_run("20261206T000200Z-cpu-lru-2", policy="cpu_lru", cpu_blocks=72, e2e_ms=80.0, ttft_ms=16.0, tok_s=62.5)
        rv_prev = self.client.get("/api/v1/runs/20261206T000200Z-cpu-lru-2/report-view?compare_to=prev")
        self.assertEqual(rv_prev.status_code, 200)
        rv_data = rv_prev.json()
        self.assertEqual(rv_data["loop_stages"]["evaluate"]["status"], "keep")
        self.assertEqual(rv_data["diff_mode"], "previous_run")
        self.assertEqual(rv_data["compared_baseline_run_id"], "20261206T000100Z-gpu-only-1")
        e2e_row = next(m for m in rv_data["metric_changes"] if m["metric"] == "client_e2e_ms_p95")
        self.assertEqual(e2e_row["baseline"], 100.0)
        self.assertEqual(e2e_row["current"], 80.0)
        self.assertEqual(e2e_row["relative_change_pct"], -20.0)

        # 2. trend excluded_count & group_by
        bad_dir = self.root / "20261206T000300Z-gpu-only-bad"
        bad_dir.mkdir()
        write_json(bad_dir / "manifest.json", {
            "schema_version": 1,
            "run_id": bad_dir.name,
            "status": "interrupted",
            "created_at_utc": "2026-12-06T00:03:00Z",
            "config": validate_config({"model_path": str(self.root), "workload_path": str(ROOT / "workloads/smoke.jsonl"), "requests": 6}),
        })
        trend_grp = self.client.get("/api/v1/reports/trend?limit=10&group_by=policy").json()
        self.assertEqual(trend_grp["excluded_count"], 1)
        self.assertEqual(trend_grp["excluded_reasons"]["interrupted"], 1)
        self.assertEqual(trend_grp["group_by"], "policy")
        self.assertEqual(len(trend_grp["grouped_summary"]), 2)

        # 3. structured eBPF capability fields & environment root hint
        integ = self.client.get("/api/v1/integrations").json()
        self.assertIn("missing_capabilities", integ["ebpf"])
        self.assertEqual(integ["ebpf"]["fallback_profile"], "sampling")
        env = self.client.get("/api/v1/environment").json()
        self.assertIn("model_root", env)
        self.assertIn("model_root_hint", env)

        # 4. optimization report-view
        opt_dir = self.root / ".optimizations" / "opt-test123"
        opt_dir.mkdir(parents=True)
        write_json(opt_dir / "history.json", {
            "schema_version": 2,
            "optimization_id": "opt-test123",
            "status": "completed",
            "max_rounds": 3,
            "options": {"max_rounds": 3, "repetitions": 3, "budgets": [72], "threshold": 5, "strategy": "adaptive_lru"},
            "best_config": {"policy": "cpu_lru", "gpu_kv_blocks": 64, "cpu_kv_blocks": 72, "trace_profile": "sampling"},
            "rounds": [{"round": 1, "outcome": "accept", "reason": "TTFT improved 20%", "paired_ttft_p95_gain_pct": 20.0}],
            "runs": [{"run_id": "20261206T000200Z-cpu-lru-2", "status": "completed"}],
            "elapsed_seconds": 1.2,
            "stop_reason": "round_budget_reached",
        })
        opt_rv = self.client.get("/api/v1/optimizations/opt-test123/report-view")
        self.assertEqual(opt_rv.status_code, 200)
        opt_data = opt_rv.json()
        self.assertEqual(opt_data["kind"], "optimization")
        self.assertEqual(opt_data["loop_stages"]["evaluate"]["status"], "accept")
        self.assertEqual(opt_data["round_progress"]["current_round"], 1)

        # 5. SSE stream endpoint
        sse = self.client.get("/api/v1/events/stream?interval_ms=300&max_events=1")
        self.assertEqual(sse.status_code, 200)
        self.assertIn("text/event-stream", sse.headers.get("content-type", ""))
        self.assertIn('"type": "heartbeat"', sse.text)

        # 6. Monitor & Report HTML include pause/resume buttons, detailed collection channel chips, and unified ?v=3 assets
        mon_html = self.client.get("/monitor").text
        self.assertIn('id="home-pause-btn"', mon_html)
        self.assertIn('id="home-resume-btn"', mon_html)
        for ch in ("ebpf", "gpu", "system", "kv"):
            self.assertIn(f'data-channel="{ch}"', mon_html)

        rpt_html = self.client.get("/report").text
        for ch in ("ebpf", "gpu", "system", "kv"):
            self.assertIn(f'data-channel="{ch}"', rpt_html)

        exp_html = self.client.get("/experiments").text
        self.assertIn('value="sampling"', exp_html)
        self.assertIn('value="gpu_only,cpu_lru"', exp_html)
        self.assertIn('min="250"', exp_html)
        self.assertNotIn("sched_mem_io", exp_html)
        self.assertNotIn("baseline,offload,adaptive", exp_html)

        run_rv = self.client.get("/api/v1/runs/20261206T000200Z-cpu-lru-2/report-view")
        self.assertEqual(run_rv.status_code, 200)
        channels = run_rv.json()["loop_stages"]["collect"]["channels"]
        self.assertEqual(channels["ebpf"]["status"], "off")
        self.assertEqual(channels["gpu"]["status"], "ok")

        # Trend grouping tolerates missing values cleanly
        grp_res = self.client.get("/api/v1/reports/trend?limit=10&group_by=cpu_kv_blocks")
        self.assertEqual(grp_res.status_code, 200)
        self.assertTrue(len(grp_res.json()["grouped_summary"]) >= 1)

    def test_ebpf_telemetry_full_fuses_into_analyze_diagnosis_and_decision(self):
        import threading
        from unittest.mock import patch
        from app.collectors import SchedulerSession
        from collector.cpu_scheduler import CollectorResult, CollectorStats, TimeAnchor
        from tools.run_experiment import analyze

        # Verify SchedulerSession defaults to telemetry_full.bt
        seen_scripts = []
        started = threading.Event()
        def fake_collect(run_id, path, **kwargs):
            seen_scripts.append(kwargs.get("script_path"))
            started.set()
            kwargs["stop_event"].wait(timeout=2)
            return CollectorResult(run_id, TimeAnchor(1000000000, 100), TimeAnchor(1000001000, 1100),
                                   stats=CollectorStats(event_count=0), target_stats=CollectorStats(event_count=0),
                                   target_pids=[42], scope="target_threads", bpftrace_exit_code=0)

        out = self.root / "20261206T000500Z-gpu-only-ebpf"
        out.mkdir()
        with patch("app.collectors.capability", return_value={"can_attempt": True}), \
                patch("app.collectors.tree_tids", return_value=[42]), \
                patch("collector.cpu_scheduler.run_collector", side_effect=fake_collect):
            session = SchedulerSession(out, 123).start()
            self.assertTrue(started.wait(timeout=2))
            session.stop()
        self.assertTrue(seen_scripts and str(seen_scripts[0]).endswith("telemetry_full.bt"))

        # Verify analyze() fuses sched_events + sched_summary via correlator into bottleneck_diagnosis & decision_record
        cfg = validate_config({
            "model_path": str(self.root),
            "workload_path": str(ROOT / "workloads/smoke.jsonl"),
            "policy": "gpu_only",
            "cpu_kv_blocks": 0,
            "trace_profile": "ebpf",
            "requests": 2,
            "sample_interval_ms": 1000,
        })
        write_json(out / "manifest.json", {
            "schema_version": 1,
            "run_id": out.name,
            "status": "completed",
            "created_at_utc": "2026-12-06T00:05:00Z",
            "measurement_started_at_utc": "2026-12-06T00:05:00Z",
            "measurement_finished_at_utc": "2026-12-06T00:05:02Z",
            "measurement_seconds": 2.0,
            "config": cfg,
            "sources": {"system": {"status": "ok"}, "gpu": {"status": "ok"}, "kv": {"status": "ok"}, "sched": {"status": "ok"}},
        })
        from datetime import datetime, timezone
        base_ns = int(datetime(2026, 12, 6, 0, 5, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        write_json(out / "sched_summary.json", {
            "start_wall_ns": base_ns,
            "start_monotonic_ns": 1_000_000_000,
            "scope": "target_threads",
        })
        (out / "sched_events.jsonl").write_text(
            json.dumps({
                "metric": "blocked", "timestamp_ns": 1_500_000_000, "tid": 42, "pid": 42,
                "comm": "vllm", "value": 45_000_000, "unit": "ns", "is_target": True,
            }) + "\n",
            encoding="utf-8",
        )
        (out / "snapshots.jsonl").write_text(
            json.dumps({
                "timestamp": "2026-12-06T00:05:01Z", "window_ms": 1000,
                "system": {"mem_available_mb": 4096}, "gpu": {"memory_used_mb": 1024},
                "kv": {"usage_ratio": 0.9, "prefix_hit_ratio": 0.2, "running_requests": 2},
                "sources": {"system": "proc", "gpu": "nvidia-smi", "kv": "vllm"},
            }) + "\n",
            encoding="utf-8",
        )
        (out / "requests.jsonl").write_text(
            json.dumps({
                "request_id": "req-1", "case_id": "c1", "success": True, "ttft_ms": 20.0,
                "e2e_ms": 100.0, "completion_tokens": 16, "output_text": "same",
                "started_at_utc": "2026-12-06T00:05:00.200000Z",
                "finished_at_utc": "2026-12-06T00:05:00.800000Z",
            }) + "\n",
            encoding="utf-8",
        )
        analysis = analyze(out)
        self.assertEqual(analysis["diagnosis"]["primary_bottleneck"], "FUTEX_LOCK_CONTENTION")
        self.assertEqual(analysis["decision_record"]["final_decision"]["decision"], "defer_for_cpu_contention")
        aligned_rows = [json.loads(line) for line in (out / "aligned_snapshots.jsonl").read_text().splitlines()]
        self.assertTrue(any(r.get("synchronization", {}).get("blocked_stall_ms", 0) >= 40.0 for r in aligned_rows))

    def test_wsl_nspid_namespace_mapping_matches_kernel_tids(self):
        from app.collectors import tree_tids
        from collector.cpu_scheduler import ThreadTracker

        proc_mock = self.root / "proc_mock"
        task_dir = proc_mock / "885" / "task" / "885"
        task_dir.mkdir(parents=True)
        (proc_mock / "885" / "stat").write_text("885 (python3) S 1 885 885\n", encoding="utf-8")
        (proc_mock / "885" / "status").write_text("Tgid:\t885\nPid:\t885\nNStgid:\t1458\t885\nNSpid:\t1458\t885\n", encoding="utf-8")
        (task_dir / "status").write_text("Tgid:\t885\nPid:\t885\nNStgid:\t1458\t885\nNSpid:\t1458\t885\n", encoding="utf-8")
        worker_task = proc_mock / "885" / "task" / "886"
        worker_task.mkdir(parents=True)
        (worker_task / "status").write_text("Tgid:\t885\nPid:\t886\nNStgid:\t1458\t885\nNSpid:\t1459\t886\n", encoding="utf-8")

        tids = tree_tids(885, proc_root=proc_mock)
        self.assertEqual(tids, [885, 886, 1458, 1459])

        tracker = ThreadTracker(target_pids=[885], proc_root=proc_mock)
        self.assertTrue(tracker.matches(1458, "python3"))
        self.assertTrue(tracker.matches(1459, "python3"))
        self.assertEqual(tracker.resolve_tgid(1458), 885)
        self.assertEqual(tracker.resolve_tgid(1459), 885)

    def test_live_loop_stages_and_last_round_outcome(self):
        # 1) Running single run with measuring phase + partial requests
        run_dir = self.root / "run-live-measuring"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = validate_config({
            "model_path": str(self.root),
            "workload_path": str(ROOT / "workloads/smoke.jsonl"),
            "policy": "cpu_lru",
            "cpu_kv_blocks": 64,
            "gpu_kv_blocks": 32,
            "requests": 10,
            "sample_interval_ms": 500,
        })
        write_json(run_dir / "manifest.json", {
            "schema_version": 1,
            "run_id": "run-live-measuring",
            "status": "running",
            "phase": "measuring",
            "config": cfg,
            "recorded_requests": 4,
            "artifacts": {"vllm": {"server_pid": None}},
        })
        res = self.client.get("/api/v1/runs/run-live-measuring/report-view")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["live_progress"]["phase"], "measuring")
        self.assertEqual(body["live_progress"]["recorded_requests"], 4)
        self.assertEqual(body["live_progress"]["planned_requests"], 10)
        for key in ("scheduler", "vllm_exp", "collect", "diagnose", "strategy", "controller", "evaluate", "report"):
            self.assertIn(key, body["loop_stages"])
            self.assertIn("progress", body["loop_stages"][key])
        self.assertEqual(body["loop_stages"]["scheduler"]["status"], "ok")
        self.assertEqual(body["loop_stages"]["vllm_exp"]["status"], "running")
        self.assertGreater(body["loop_stages"]["vllm_exp"]["progress"], 30)
        self.assertEqual(body["loop_stages"]["evaluate"]["status"], "pending")

        # 2) Comparison batch while round 2 is running after round 1 regressed
        base_dir = self._make_run("cmp-r1-base", policy="gpu_only", cpu_blocks=0, e2e_ms=100.0)
        r2_reg = self._make_run("cmp-r2-reg", policy="cpu_lru", cpu_blocks=64, e2e_ms=120.0)
        r3_dir = self.root / "cmp-r3-live"
        r3_dir.mkdir(parents=True, exist_ok=True)
        write_json(r3_dir / "manifest.json", {
            "schema_version": 1,
            "run_id": "cmp-r3-live",
            "status": "running",
            "phase": "analyzing",
            "config": cfg,
            "recorded_requests": 10,
            "artifacts": {},
        })
        comp_dir = self.root / ".comparisons" / "cmp-live-001"
        comp_dir.mkdir(parents=True, exist_ok=True)
        write_json(comp_dir / "manifest.json", {
            "schema_version": 1,
            "comparison_id": "cmp-live-001",
            "status": "running",
            "phase": "running",
            "created_at_utc": "2026-12-06T00:05:00Z",
            "config": {"base_config": cfg, "policies": ["gpu_only", "cpu_lru"], "trace_profiles": ["ebpf"], "repetitions": 2},
            "completed_runs": 2,
            "planned_runs": 4,
            "members": [
                {"repeat": 1, "policy": "gpu_only", "trace_profile": "ebpf", "run_id": base_dir.name, "status": "completed"},
                {"repeat": 1, "policy": "cpu_lru", "trace_profile": "ebpf", "run_id": r2_reg.name, "status": "completed"},
                {"repeat": 2, "policy": "cpu_lru", "trace_profile": "ebpf", "run_id": "cmp-r3-live", "status": "running"},
                {"repeat": 2, "policy": "gpu_only", "trace_profile": "ebpf", "run_id": None, "status": "pending"},
            ],
        })
        comp_res = self.client.get("/api/v1/comparisons/cmp-live-001/report-view")
        self.assertEqual(comp_res.status_code, 200)
        comp_body = comp_res.json()
        self.assertEqual(comp_body["live_progress"]["phase"], "analyzing")
        self.assertEqual(comp_body["loop_stages"]["evaluate"]["status"], "running")
        self.assertIsNotNone(comp_body["last_round_outcome"])
        self.assertEqual(comp_body["last_round_outcome"]["branch"], "regression")
        self.assertGreater(comp_body["last_round_outcome"]["delta_pct"], 10.0)

        # 3) HTML UI controls are served cleanly with v=5 assets
        for page in ("/monitor", "/report"):
            html = self.client.get(page).text
            self.assertIn("id=\"loop-stage-stepper\"", html)
            self.assertIn("id=\"loop-last-round-latch\"", html)
            self.assertIn("node-prog-fill", html)
            self.assertIn("app.js?v=5", html)


if __name__ == "__main__":
    unittest.main()
