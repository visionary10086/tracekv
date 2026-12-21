"""Exercise preview and scheduling against identical, run-scoped evidence."""
from pathlib import Path
import tempfile
import unittest
from evidence_fixtures import repeated_waits
from unittest.mock import patch

from fastapi.testclient import TestClient
from app.decisions import build_optimization_report_view
from app.jobs import Jobs
from app.main import app
from app.optimization import Options
from app.provenance import read_json
from app.timeline import stamp
from contracts.monitoring import MonitoringProfile
from policy.monitoring import evaluate
from policy.optimization import propose_multi
from policy.window_advice import choose
from tools.optimize import optimize
from tools.run_experiment import append_json, write_json


class WindowOptimizerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = dict(model_path=tmp.name, requests=100, sample_interval_ms=1000)
        self.pattern = "hot"
        self.truncate = False
        self.mismatch = False

    def run_fixture(self, out):
        manifest = read_json(out / "manifest.json")
        cfg = manifest["config"]
        manifest.update(status="completed", git_worktree_dirty=False,
                        measurement_started_at_utc=stamp(1000), measurement_finished_at_utc=stamp(1010))
        for key in ("git_commit", "workload_sha256", "model_weights_digest",
                    "config.json_sha256", "tokenizer_config.json_sha256"):
            manifest[key] = "fixture"
        write_json(out / "manifest.json", manifest)
        samples = []
        for i in range(4 if self.truncate else 11):
            row = dict(run_id=out.name, timestamp=stamp(1000 + i), sources=dict(kv="vllm", system="proc"),
                       kv=dict(usage_ratio=.92, counters=dict(prefix_cache_queries_total=i*200,
                                                             prefix_cache_hits_total=i*10)),
                       system=dict(mem_available_mb=7000))
            samples.append(row)
            append_json(out / "snapshots.jsonl", row)
        # A different run must never extend the measured window.
        append_json(out / "snapshots.jsonl", dict(samples[-1], timestamp=stamp(1010), run_id="other"))
        for i in range(100):
            if self.pattern == "hot":
                case = "hot" if i % 5 else str(i)
            elif self.pattern == "scan":
                case = f"repeat-{i % 5}" if i % 3 == 0 else f"scan-{i}"
            else:
                case = str(i % 5)
            text = "changed" if self.mismatch and cfg["gpu_policy"] == "gpu_lfu" else "ok"
            append_json(out / "requests.jsonl", dict(run_id=out.name, request_id=i, case_id=case,
                        started_at_utc=stamp(1000 + i/10), output_text=text, success=True,
                        input_prefix_sha256=case, finish_reason="stop"))
        write_json(out / "request_summary.json", dict(successful_requests=100, failed_requests=0,
                   client_e2e_ms_p95=200, successful_requests_per_second=5, successful_output_tokens_per_second=10,
                   client_ttft_ms_p95=100 if cfg["gpu_policy"] == "gpu_lru" else 80, slo={"configured": False}))
        write_json(out / "analysis.json", dict(diagnosis={}, kv_monitoring=evaluate(manifest, samples, [], [], []),
                   gpu_cache=dict(gpu_policy=cfg["gpu_policy"], evicted_blocks=8)))

    def task(self, **kwargs):
        # Preview parity tests exercise the explicit recommendation-only (conservative) mode.
        opts = dict(strategy="adaptive_multi", decision_mode="conservative", use_offline_replay=False,
                    screen_candidates=0, max_rounds=1, budgets=[72], window_seconds=8,
                    gpu_policies=["gpu_clock", "gpu_slru", "gpu_lfu"], policies=["cpu_lru"])
        return read_json(optimize(self.base, self.root, runner=self.run_fixture, **dict(opts, **kwargs)))

    def test_same_candidate_order_different_loads_and_preview_parity(self):
        for pattern, target in [("hot", "gpu_lfu"), ("scan", "gpu_slru"), ("cyclic", "cpu_lru")]:
            with self.subTest(pattern=pattern):
                self.pattern = pattern
                previous = set(self.root.glob(".recommendations/*.json"))
                state = self.task()
                step = state["rounds"][0]
                self.assertEqual(len(state["runs"]), 7)
                self.assertEqual(step["selection"]["selected"]["id"], target)
                self.assertEqual(step["selection"]["samples"], 9)
                self.assertEqual(set(self.root.glob(".recommendations/*.json")), previous)
                with patch("app.main.jobs", Jobs(self.root)):
                    response = TestClient(app).post("/api/v1/strategies/evaluate-window",
                        json={"run_id": step["source_run_id"], "window_seconds": 8})
                self.assertEqual(response.status_code, 200, response.text)
                advice = response.json()
                self.assertEqual(step["selection"]["preview"], advice["evidence"]["ranked"][0])
                for key, value in advice["config_patch"].items():
                    self.assertEqual(step["candidate_config"][key], value)
                view = build_optimization_report_view(self.root, state["optimization_id"])
                self.assertIn(target, view["loop_stages"]["strategy"]["note"])
                report = self.root / ".optimizations" / state["optimization_id"] / "report.md"
                self.assertIn(advice["reason"], report.read_text())

    def test_incumbent_is_resampled_and_exhaustion_does_not_enumerate(self):
        state = self.task(max_rounds=4)
        first, second = state["rounds"]
        self.assertEqual(first["outcome"], "accept")
        self.assertEqual(second["source_run_id"], first["pairs"][-1]["candidate"]["run_id"])
        self.assertEqual(second["candidate_config"]["policy"], "cpu_lru")
        self.assertEqual(second["outcome"], "rollback")
        self.assertEqual(state["last_window"]["source_run_id"], second["pairs"][-1]["baseline"]["run_id"])
        self.assertEqual(state["stop_reason"], "candidates_exhausted")

    def test_exclusion_and_mismatch_never_override_guards(self):
        state = self.task(gpu_policies=["gpu_clock"])
        self.assertEqual(state["rounds"][0]["selection"]["skipped"][0]["id"], "gpu_lfu")
        self.assertEqual(state["rounds"][0]["candidate_config"]["policy"], "cpu_lru")
        self.mismatch = True
        state = self.task(max_rounds=2)
        self.assertEqual(state["rounds"][0]["reason"], "output_mismatch")
        self.assertEqual(state["best_config"]["gpu_policy"], "gpu_lru")
        self.assertEqual(state["rounds"][1]["selection"]["selected"]["id"], "cpu_lru")

    def test_stale_window_cannot_start_a_trial(self):
        self.truncate = True
        state = self.task()
        self.assertEqual(state["rounds"], [])
        self.assertEqual(state["stop_reason"], "insufficient_window_evidence")
        view = build_optimization_report_view(self.root, state["optimization_id"])
        self.assertEqual(view["basic"]["final_decision"]["decision"], "insufficient_evidence_uncompared")
        self.assertEqual(view["basic"]["final_decision"]["label"], "证据不足，尚未完成对照")
        with self.assertRaises(ValueError):
            Options(window_seconds=0)

    def test_live_cost_alert_and_memory_guard(self):
        cfg = dict(policy="cpu_lru", gpu_policy="gpu_lru", gpu_kv_blocks=33, cpu_kv_blocks=72)
        profile = MonitoringProfile()
        manifest = dict(run_id="fixture", config=cfg, measurement_started_at_utc=stamp(1000),
                        measurement_finished_at_utc=stamp(1010))
        mon = evaluate(manifest, [], [], [], [])
        metrics = mon["metrics"]
        for key, val in dict(reload_ms_p95=45, host_available_mb_min=6000, kv_usage_peak=.6).items():
            metrics[key].update(value=val, observations=8)
        metrics["total_hit_ratio"].update(value=.7, queried_tokens=1000)
        evidence = dict(run_id="fixture", window_seconds=60, samples=8, start=stamp(1000), end=stamp(1010),
                        case_reuse={}, metrics=metrics, block_reuse={"status": "ranked", "preferred": {
                            "cpu_lru": "recent_reuse", "cpu_sieve": "evicted_without_load"}})
        search = dict(live=True, policies=["cpu_sieve"], gpu_policies=[], tested=set(), tested_gpu=set(), mismatched=set())
        analysis = dict(search=search, kv_monitoring=mon)
        def decide():
            analysis["window_advice"] = choose(cfg, evidence.copy(), profile.thresholds, 72)
            return propose_multi(cfg, analysis, [72])
        self.assertEqual(decide()[0]["policy"], "cpu_sieve")
        self.assertTrue(analysis["selection"]["cost_warning"])
        metrics["total_hit_ratio"]["value"] = .1
        self.assertEqual(decide()[0], dict(cfg, policy="cpu_sieve"))
        self.assertEqual(analysis["selection"]["skipped"][0]["id"], "gpu_only")
        search["live"] = False
        self.assertEqual(decide()[0]["policy"], "gpu_only")
        search["live"] = True
        metrics["host_available_mb_min"]["value"] = 500
        self.assertEqual(decide(), (None, "gpu_only_comparison_requires_restart"))

    def test_cpu_contention_runs_before_empty_window_and_carries_winner_to_next_round(self):
        def runner(out):
            manifest = read_json(out / "manifest.json")
            cfg = manifest["config"]
            manifest.update(status="completed", git_worktree_dirty=False,
                            measurement_started_at_utc=stamp(1000), measurement_finished_at_utc=stamp(1010))
            for key in ("git_commit", "workload_sha256", "model_weights_digest",
                        "config.json_sha256", "tokenizer_config.json_sha256"):
                manifest[key] = "fixture"
            write_json(out / "manifest.json", manifest)
            # Initial concurrency=2 has an empty/truncated cache window (only 2 samples),
            # while concurrency=1 has a full continuous window.
            sample_n = 2 if cfg["concurrency"] > 1 else 11
            samples = []
            for i in range(sample_n):
                row = dict(run_id=out.name, timestamp=stamp(1000 + i), sources=dict(kv="vllm", system="proc"),
                           kv=dict(usage_ratio=.92, counters=dict(prefix_cache_queries_total=i * 200,
                                                                  prefix_cache_hits_total=i * 10)),
                           system=dict(mem_available_mb=7000))
                samples.append(row)
                append_json(out / "snapshots.jsonl", row)
            for i in range(cfg["requests"]):
                case = "hot" if i % 5 else str(i)
                append_json(out / "requests.jsonl", dict(run_id=out.name, request_id=i, case_id=case,
                            started_at_utc=stamp(1000 + i / 2.0), output_text="ok", finish_reason="stop", success=True,
                            input_prefix_sha256=case))
            ttft = 1000.0 if cfg["concurrency"] > 1 else (750.0 if cfg["policy"] == "cpu_lru" else 850.0)
            tok_s = 40.0 if cfg["concurrency"] > 1 else (42.0 if cfg["policy"] == "cpu_lru" else 39.0)
            write_json(out / "request_summary.json", dict(
                successful_requests=cfg["requests"], failed_requests=0,
                client_ttft_ms_p95=ttft, successful_output_tokens_per_second=tok_s,
                successful_requests_per_second=2.0, slo={"configured": False},
            ))
            if cfg["concurrency"] > 1:
                write_json(out / "decision_record.json", {
                    "final_decision": {"decision": "defer_for_cpu_contention", "next_action": "compare_cpu_contention"},
                })
            write_json(out / "analysis.json", dict(
                diagnosis=repeated_waits() if cfg["concurrency"] > 1 else {}, kv_monitoring=evaluate(manifest, samples, [], [], []),
                gpu_cache=dict(gpu_policy=cfg["gpu_policy"], evicted_blocks=8),
            ))

        base = dict(self.base, requests=10, concurrency=2, gpu_kv_blocks=60)
        state = read_json(optimize(
            base, self.root, runner=runner,
            strategy="adaptive_multi", quick_explore=True, max_rounds=2, window_seconds=8,
            gpu_policies=["gpu_lfu"], policies=["cpu_lru"], budgets=[72],
        ))
        self.assertEqual(len(state["rounds"]), 2)
        r1, r2 = state["rounds"]
        self.assertEqual(r1["action_kind"], "concurrency")
        self.assertEqual(r1["config_diff"], {"concurrency": {"baseline": 2, "candidate": 1}})
        self.assertEqual(r1["candidate_config"]["gpu_kv_blocks"], 60)
        self.assertEqual(r1["outcome"], "provisional_accept")
        self.assertEqual(r2["baseline_config"]["concurrency"], 1)
        self.assertEqual(r2["source_run_id"], r1["pairs"][-1]["candidate"]["run_id"])
        self.assertEqual(r2["candidate_config"]["gpu_kv_blocks"], 60)
        self.assertEqual(state["best_config"]["concurrency"], 2)
        self.assertEqual(state["exploration_config"]["concurrency"], 1)
