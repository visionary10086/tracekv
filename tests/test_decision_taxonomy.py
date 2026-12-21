"""Tests for WP-4 decision taxonomy, extended report metrics, timing breakdown, replay API, and trend isolation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.comparisons import Comparisons
from app.decisions import (
    RUN_PHASE_BANDS,
    RUN_PHASE_NODES,
    _default_optimization_options,
    build_optimization_report_view,
    build_recent_trend,
    build_run_report_view,
    run_progress,
)
from app.jobs import Jobs
from app.main import app
from app.runtime import identity
from tools.report import optimization_report
from tools.run_experiment import append_json, validate_config, write_json

ROOT = Path(__file__).resolve().parents[1]


class DecisionTaxonomyAndReportingTests(unittest.TestCase):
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

    def _write_opt(self, task_id: str, state: dict) -> Path:
        folder = self.root / ".optimizations" / task_id
        folder.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "optimization_id": task_id,
            "status": "completed",
            "max_rounds": 3,
            "options": {"max_rounds": 3, "repetitions": 3, "budgets": [72], "threshold": 5, "strategy": "adaptive_multi"},
            "best_config": {
                "policy": "gpu_only",
                "gpu_policy": "gpu_lru",
                "gpu_kv_blocks": 64,
                "cpu_kv_blocks": 0,
                "trace_profile": "sampling",
                "workload_path": str(ROOT / "workloads/gen-normal-chat.jsonl"),
            },
            "rounds": [],
            "runs": [],
            "elapsed_seconds": 12.0,
            **state,
        }
        write_json(folder / "history.json", payload)
        return folder

    def _make_completed_run(
        self,
        run_id: str,
        *,
        workload_rel: str = "workloads/gen-normal-chat.jsonl",
        reused_server: bool = False,
        startup_s: float = 12.5,
        switch_s: float = 0.02,
        warmup_s: float = 1.2,
        measure_s: float = 8.4,
        analysis_s: float = 0.35,
        ttft_p50: float = 18.0,
        ttft_p95: float = 24.0,
        e2e_p50: float = 95.0,
        e2e_p95: float = 120.0,
        tpot_p50: float = 6.2,
        tpot_p95: float = 8.5,
        tok_s: float = 62.5,
        req_s: float = 2.5,
        avg_prompt: float = 128.0,
        avg_comp: float = 48.0,
        completeness_rate: float = 1.0,
        created_at: str = "2026-12-20T00:00:00Z",
    ) -> Path:
        out = self.root / run_id
        out.mkdir(parents=True, exist_ok=True)
        cfg = validate_config({
            "model_path": str(self.root),
            "workload_path": str(ROOT / workload_rel),
            "policy": "gpu_only",
            "gpu_policy": "gpu_lru",
            "gpu_kv_blocks": 64,
            "cpu_kv_blocks": 0,
            "requests": 10,
            "concurrency": 1,
            "sample_interval_ms": 1000,
        }, check_paths=False)
        write_json(out / "manifest.json", {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "phase": "finished",
            "created_at_utc": created_at,
            "finished_at_utc": created_at,
            "reused_server": reused_server,
            "server_startup_seconds": startup_s,
            "policy_switch_seconds": switch_s,
            "warmup_seconds": warmup_s,
            "measurement_seconds": measure_s,
            "analysis_seconds": analysis_s,
            "config": cfg,
            "recorded_requests": 10,
            "sources": {"system": {"status": "ok"}, "gpu": {"status": "ok"}, "kv": {"status": "ok"}},
        })
        write_json(out / "request_summary.json", {
            "requests": 10,
            "successful_requests": 10,
            "failed_requests": 0,
            "client_ttft_ms_p50": ttft_p50,
            "client_ttft_ms_p95": ttft_p95,
            "client_e2e_ms_p50": e2e_p50,
            "client_e2e_ms_p95": e2e_p95,
            "client_tpot_estimate_ms_p50": tpot_p50,
            "client_tpot_estimate_ms_p95": tpot_p95,
            "successful_output_tokens_per_second": tok_s,
            "successful_requests_per_second": req_s,
            "avg_prompt_tokens": avg_prompt,
            "avg_completion_tokens": avg_comp,
            "output_completeness_rate": completeness_rate,
            "is_short_probe_like": avg_comp <= 4,
            "output_completeness": {"total": 10, "successful": 10, "incomplete": 0, "all_complete": True},
        })
        for i in range(6):
            append_json(out / "requests.jsonl", {
                "request_id": i,
                "case_id": f"case-{i % 2}",
                "input_prefix_sha256": f"pref-{i % 2}",
                "prompt_tokens": 64,
                "completion_tokens": 32,
                "success": True,
            })
        return out

    def test_phase_bands_and_default_options(self):
        self.assertEqual(RUN_PHASE_BANDS["switching_policy"], (10.0, 14.0))
        self.assertEqual(RUN_PHASE_NODES["switching_policy"], "scheduler")
        p_start = run_progress({"status": "running", "phase": "starting_server", "config": {"requests": 10}})
        p_switch = run_progress({"status": "running", "phase": "switching_policy", "config": {"requests": 10}})
        p_warm = run_progress({"status": "running", "phase": "warmup", "config": {"requests": 10}})
        self.assertLess(p_start["pct"], p_switch["pct"])
        self.assertLess(p_switch["pct"], p_warm["pct"])
        self.assertEqual(p_switch["active_node"], "scheduler")

        defaults = _default_optimization_options()
        self.assertEqual(defaults["auto_token_limit"], 0)
        self.assertIs(defaults["live"], True)
        self.assertEqual(defaults["decision_mode"], "active_explore")
        self.assertIs(defaults["use_offline_replay"], True)

    def test_three_way_baseline_retention_taxonomy(self):
        # 1. baseline_verified_best: valid_comparisons > 0 + regression reason
        self._write_opt("opt-reg", {
            "comparison_summary": {
                "evaluated_rounds": 1, "valid_comparisons": 1,
                "accepted_rounds": 0, "rollback_rounds": 1, "inconclusive_rounds": 0, "reused_server_runs": 1,
            },
            "rounds": [{
                "round": 1, "evaluated": True, "outcome": "rollback",
                "reason": "e2e_regression", "paired_ttft_p95_gain_pct": [-8.0, -5.0, -6.0],
                "pairs": [],
            }],
            "stop_reason": "candidates_exhausted",
        })
        v_reg = build_optimization_report_view(self.root, "opt-reg")
        self.assertEqual(v_reg["basic"]["final_decision"]["decision"], "baseline_verified_best")
        self.assertEqual(v_reg["basic"]["final_decision"]["label"], "当前基线表现最佳（已完成对照验证）")

        # 1b. baseline_verified_best via median_score_pct <= 0 (legacy without comparison_summary)
        self._write_opt("opt-neg-score", {
            "scoring": "balanced_v1",
            "rounds": [{
                "round": 1, "evaluated": True, "outcome": "rollback",
                "reason": "composite_below_threshold", "median_score_pct": -1.5,
                "pairs": [],
            }],
            "stop_reason": "candidates_exhausted",
        })
        v_neg = build_optimization_report_view(self.root, "opt-neg-score")
        self.assertEqual(v_neg["comparison_summary"]["valid_comparisons"], 1)
        self.assertEqual(v_neg["basic"]["final_decision"]["decision"], "baseline_verified_best")
        self.assertEqual(v_neg["basic"]["final_decision"]["label"], "当前基线表现最佳（已完成对照验证）")

        # 2. no_significant_gain: valid_comparisons > 0 + positive but below threshold
        self._write_opt("opt-small-gain", {
            "scoring": "balanced_v1",
            "rounds": [{
                "round": 1, "evaluated": True, "outcome": "rollback",
                "reason": "composite_below_threshold", "median_score_pct": 2.4,
                "paired_ttft_p95_gain_pct": [2.0, 2.5, 3.0],
                "pairs": [],
            }],
            "stop_reason": "candidates_exhausted",
        })
        v_small = build_optimization_report_view(self.root, "opt-small-gain")
        self.assertEqual(v_small["basic"]["final_decision"]["decision"], "no_significant_gain")
        self.assertEqual(v_small["basic"]["final_decision"]["label"], "暂无显著收益（已完成对照，差异未达门槛）")

        # 2b. no_significant_gain via paired_ttft_gain_below_threshold with positive gains
        self._write_opt("opt-ttft-small", {
            "rounds": [{
                "round": 1, "evaluated": True, "outcome": "rollback",
                "reason": "paired_ttft_gain_below_threshold",
                "paired_ttft_p95_gain_pct": [1.2, 2.8, 3.1],
                "pairs": [],
            }],
            "stop_reason": "candidates_exhausted",
        })
        v_ttft = build_optimization_report_view(self.root, "opt-ttft-small")
        self.assertEqual(v_ttft["basic"]["final_decision"]["decision"], "no_significant_gain")

        # 3. insufficient_evidence_uncompared: valid_comparisons == 0
        for task_id, extra in (
            ("opt-no-win", {"rounds": [], "stop_reason": "insufficient_window_evidence"}),
            ("opt-no-evict", {
                "rounds": [{"round": 1, "evaluated": True, "outcome": "inconclusive", "reason": "no_gpu_eviction_observed", "pairs": []}],
                "stop_reason": "no_gpu_eviction_observed",
            }),
            ("opt-trunc", {"rounds": [], "stop_reason": "output_incomplete_or_truncated"}),
        ):
            self._write_opt(task_id, extra)
            v_ins = build_optimization_report_view(self.root, task_id)
            self.assertEqual(v_ins["comparison_summary"]["valid_comparisons"], 0)
            self.assertEqual(v_ins["basic"]["final_decision"]["decision"], "insufficient_evidence_uncompared")
            self.assertEqual(v_ins["basic"]["final_decision"]["label"], "证据不足，尚未完成对照")

    def test_extended_metrics_timing_replays_and_markdown_report(self):
        r1 = self._make_completed_run("run-cold", reused_server=False, startup_s=15.0, switch_s=0.0, warmup_s=1.0, measure_s=10.0, analysis_s=0.5)
        r2 = self._make_completed_run("run-warm", reused_server=True, startup_s=0.0, switch_s=0.05, warmup_s=0.8, measure_s=9.5, analysis_s=0.4)

        run_view = build_run_report_view(r1)
        self.assertEqual(run_view["basic"]["ttft_p50_ms"], 18.0)
        self.assertEqual(run_view["basic"]["e2e_p50_ms"], 95.0)
        self.assertEqual(run_view["basic"]["tpot_p50_ms"], 6.2)
        self.assertEqual(run_view["basic"]["tpot_p95_ms"], 8.5)
        self.assertEqual(run_view["basic"]["throughput_req_s"], 2.5)
        self.assertEqual(run_view["basic"]["avg_prompt_tokens"], 128.0)
        self.assertEqual(run_view["basic"]["avg_completion_tokens"], 48.0)
        self.assertEqual(run_view["basic"]["output_completeness_rate"], 1.0)
        self.assertIsNone(run_view["basic"]["output_consistency_rate"])
        self.assertIs(run_view["basic"]["is_short_probe_like"], False)
        self.assertEqual(run_view["basic"]["workload_category"], "normal_generation")
        self.assertEqual(run_view["timing_summary"]["reused_server"], False)
        self.assertEqual(run_view["timing_summary"]["server_startup_seconds"], 15.0)

        replays = [{
            "source_run_id": "run-cold",
            "status": "ok",
            "trace_source": "request_prefix_trace",
            "total_accesses": 24,
            "unique_blocks": 10,
            "elapsed_ms": 1.25,
            "gpu_results": [
                {"policy": "gpu_slru", "hit_rate": 0.625, "hit_rate_delta_vs_incumbent": 0.125, "evictions": 4, "recomputed_blocks": 9},
                {"policy": "gpu_lru", "hit_rate": 0.5, "hit_rate_delta_vs_incumbent": 0.0, "evictions": 6, "recomputed_blocks": 12},
            ],
            "cpu_results": [],
        }]
        opt_folder = self._write_opt("opt-full", {
            "decision_mode": "active_explore",
            "offline_replays": replays,
            "diagnostics": [{"kind": "output_protection_blocked", "source_run_id": "run-cold", "mutated": False}],
            "initial": {
                "run_id": "run-cold",
                "config": {
                    "policy": "gpu_only", "gpu_policy": "gpu_lru", "gpu_kv_blocks": 64,
                    "cpu_kv_blocks": 0, "trace_profile": "sampling",
                    "workload_path": str(ROOT / "workloads/gen-normal-chat.jsonl"),
                },
                "request_summary": json.loads((r1 / "request_summary.json").read_text(encoding="utf-8")),
            },
            "runs": [
                {"run_id": "run-cold", "role": "initial", "status": "completed"},
                {"run_id": "run-warm", "role": "candidate", "status": "completed", "reused_server": True},
            ],
            "rounds": [{
                "round": 1, "evaluated": True, "outcome": "rollback",
                "reason": "paired_ttft_gain_below_threshold",
                "paired_ttft_p95_gain_pct": [2.0],
                "pairs": [{
                    "repeat": 1, "order": ["baseline", "candidate"],
                    "baseline": {"run_id": "run-cold", "output_digest": "aaa", "request_summary": json.loads((r1 / "request_summary.json").read_text(encoding="utf-8"))},
                    "candidate": {"run_id": "run-warm", "output_digest": "aaa", "request_summary": json.loads((r2 / "request_summary.json").read_text(encoding="utf-8"))},
                }],
            }],
            "stop_reason": "candidates_exhausted",
        })
        opt_view = build_optimization_report_view(self.root, "opt-full")
        self.assertEqual(opt_view["decision_mode"], "active_explore")
        self.assertEqual(opt_view["offline_replays"], replays)
        self.assertEqual(opt_view["output_protection"], {
            "enforced": True, "auto_mutation_disabled": True, "blocked_diagnostics": 1,
        })
        self.assertEqual(opt_view["timing_summary"]["reused_server_runs"], 1)
        self.assertEqual(opt_view["timing_summary"]["cold_start_runs"], 1)
        self.assertAlmostEqual(opt_view["timing_summary"]["total_server_startup_seconds"], 15.0)
        self.assertAlmostEqual(opt_view["timing_summary"]["total_policy_switch_seconds"], 0.05)
        self.assertAlmostEqual(opt_view["timing_summary"]["total_measurement_seconds"], 19.5)
        self.assertEqual(opt_view["basic"]["output_consistency_rate"], 1.0)
        self.assertEqual(opt_view["basic"]["avg_prompt_tokens"], 128.0)
        self.assertEqual(opt_view["basic"]["workload_category"], "normal_generation")

        state = json.loads((opt_folder / "history.json").read_text(encoding="utf-8"))
        optimization_report(opt_folder, state)
        md = (opt_folder / "report.md").read_text(encoding="utf-8")
        self.assertIn("阶段耗时拆解", md)
        self.assertIn("离线轨迹回放预筛", md)
        self.assertIn("gpu_slru", md)
        self.assertIn("暂无显著收益（已完成对照，差异未达门槛）", md)

    def test_replay_api_and_sse_timing_fields(self):
        self._make_completed_run("run-replay-1")
        resp = self.client.post("/api/v1/runs/run-replay-1/replay", json={
            "gpu_policies": ["gpu_lru", "gpu_slru"],
            "cpu_policies": ["cpu_lru"],
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["run_id"], "run-replay-1")
        self.assertEqual(len(data["gpu_results"]), 2)

        missing = self.client.post("/api/v1/runs/does-not-exist/replay", json={})
        self.assertEqual(missing.status_code, 404)

        bad = self.client.post("/api/v1/runs/run-replay-1/replay", json={"gpu_capacity": -5})
        self.assertEqual(bad.status_code, 422)

        # Running run exposes active_run_reused_server and active_run_timing via SSE
        live_dir = self.root / "run-live-sse"
        live_dir.mkdir()
        write_json(live_dir / "manifest.json", {
            "run_id": "run-live-sse",
            "status": "running",
            "phase": "switching_policy",
            "runner_identity": identity(),
            "reused_server": True,
            "server_startup_seconds": 0.0,
            "policy_switch_seconds": 0.03,
            "warmup_seconds": 0.0,
            "measurement_seconds": 0.0,
            "analysis_seconds": 0.0,
            "recorded_requests": 0,
            "config": {"policy": "gpu_only", "gpu_policy": "gpu_lru", "requests": 10},
        })
        sse = self.client.get("/api/v1/events/stream?interval_ms=300&max_events=1")
        self.assertEqual(sse.status_code, 200)
        line = next(l for l in sse.text.splitlines() if l.startswith("data: "))
        payload = json.loads(line[6:])
        self.assertIs(payload["active_run_reused_server"], True)
        self.assertEqual(payload["active_run_timing"]["policy_switch_seconds"], 0.03)

    def test_trend_isolates_short_probe_from_normal_generation(self):
        self._make_completed_run(
            "run-probe",
            workload_rel="workloads/verify-hot.jsonl",
            created_at="2026-12-20T00:01:00Z",
            avg_comp=1.0,
        )
        self._make_completed_run(
            "run-normal",
            workload_rel="workloads/gen-normal-chat.jsonl",
            created_at="2026-12-20T00:02:00Z",
            avg_comp=48.0,
        )
        trend = build_recent_trend(self.root, limit=10)
        self.assertEqual(trend["count"], 1)
        self.assertEqual(trend["other_groups_count"], 1)
        self.assertEqual(trend["items"][0]["run_id"], "run-normal")
        self.assertEqual(trend["items"][0]["workload_category"], "normal_generation")
        categories = {g["workload_category"] for g in trend["comparability_groups"]}
        self.assertEqual(categories, {"short_probe", "normal_generation"})


if __name__ == "__main__":
    unittest.main()
