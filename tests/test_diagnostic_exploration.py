"""Regression tests for P0 fixes, balanced fast-exploration, and diagnostic-driven optimization."""
import json
from pathlib import Path
import tempfile
import unittest
from evidence_fixtures import repeated_waits
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import integrations, main as app_main
from app.decisions import build_optimization_report_view
from app.jobs import Jobs
from app.optimization import Controller, Options
from app.provenance import output_completeness, read_json
from app.timeline import stamp
from policy.monitoring import evaluate as evaluate_monitoring
from policy.optimization import evaluate_pairs, evaluate_quick_pair
from tools.optimize import optimize
from tools.run_experiment import append_json, write_json


def _make_pair(base_ttft, base_tok, cand_ttft, cand_tok, *, complete=True, match=True, reqs=10):
    base = {
        "run_id": "base-1",
        "config": {"requests": reqs, "policy": "gpu_only", "gpu_policy": "gpu_lru", "concurrency": 2},
        "output_digest": "digest-a",
        "output_count": reqs,
        "output_completeness": {"total": reqs, "successful": reqs, "truncated": 0 if complete else reqs,
                                "unclosed_think": 0, "incomplete": 0 if complete else reqs,
                                "all_complete": complete, "all_truncated": not complete},
        "request_summary": {
            "successful_requests": reqs,
            "failed_requests": 0,
            "client_ttft_ms_p95": base_ttft,
            "successful_output_tokens_per_second": base_tok,
            "successful_requests_per_second": 2.0,
            "slo": {"configured": False},
        },
    }
    cand = {
        "run_id": "cand-1",
        "config": {"requests": reqs, "policy": "gpu_only", "gpu_policy": "gpu_lru", "concurrency": 1},
        "output_digest": "digest-a" if match else "digest-b",
        "output_count": reqs,
        "output_completeness": {"total": reqs, "successful": reqs, "truncated": 0 if complete else reqs,
                                "unclosed_think": 0, "incomplete": 0 if complete else reqs,
                                "all_complete": complete, "all_truncated": not complete},
        "request_summary": {
            "successful_requests": reqs,
            "failed_requests": 0,
            "client_ttft_ms_p95": cand_ttft,
            "successful_output_tokens_per_second": cand_tok,
            "successful_requests_per_second": 2.2,
            "slo": {"configured": False},
        },
    }
    return [{"repeat": 1, "baseline": base, "candidate": cand}]


class DiagnosticExplorationTests(unittest.TestCase):
    def test_balanced_exploration_four_spec_examples(self):
        # Baseline: 1000 ms, 40 tok/s
        # 1) Latency -5% (950 ms), throughput -5% (38 tok/s) -> provisional_accept
        dec, reason, _ = evaluate_quick_pair(_make_pair(1000.0, 40.0, 950.0, 38.0), 5.0)
        self.assertEqual((dec, reason), ("provisional_accept", "exploration_balanced_gain"))
        # 2) Throughput +5% (42 tok/s), latency +5% (1050 ms) -> provisional_accept
        dec, reason, _ = evaluate_quick_pair(_make_pair(1000.0, 40.0, 1050.0, 42.0), 5.0)
        self.assertEqual((dec, reason), ("provisional_accept", "exploration_balanced_gain"))
        # 3) Latency -20% (800 ms), throughput -10% (36 tok/s) -> rollback
        dec, reason, _ = evaluate_quick_pair(_make_pair(1000.0, 40.0, 800.0, 36.0), 5.0)
        self.assertEqual((dec, reason), ("rollback", "exploration_gain_below_threshold"))
        # 4) Both improve 2% (980 ms, 40.8 tok/s) -> rollback
        dec, reason, _ = evaluate_quick_pair(_make_pair(1000.0, 40.0, 980.0, 40.8), 5.0)
        self.assertEqual((dec, reason), ("rollback", "exploration_gain_below_threshold"))

    def test_exploration_rejects_truncated_mismatched_missing_and_formal_stays_strict(self):
        dec, reason, _ = evaluate_quick_pair(_make_pair(1000.0, 40.0, 800.0, 50.0, complete=False), 5.0)
        self.assertEqual((dec, reason), ("inconclusive", "output_incomplete_or_truncated"))
        dec, reason, _ = evaluate_quick_pair(_make_pair(1000.0, 40.0, 800.0, 50.0, match=False), 5.0)
        self.assertEqual((dec, reason), ("inconclusive", "output_mismatch"))
        dec, reason, _ = evaluate_quick_pair(_make_pair(1000.0, 40.0, None, 50.0), 5.0)
        self.assertEqual((dec, reason), ("inconclusive", "key_metrics_unavailable"))
        # Formal mode with 10 requests still cannot accept even with 3 identical pairs!
        formal_pair = _make_pair(1000.0, 40.0, 800.0, 50.0, reqs=10)[0]
        for role in ("baseline", "candidate"):
            formal_pair[role]["identities"] = {"git_commit": "abc", "git_worktree_dirty": False}
        f_dec, f_reason, _ = evaluate_pairs([formal_pair, formal_pair, formal_pair], 5.0)
        self.assertEqual((f_dec, f_reason), ("inconclusive", "insufficient_successful_requests"))

    def test_options_exploration_defaults_and_formal_guard(self):
        opt = Options(quick_explore=True)
        self.assertEqual(opt.repetitions, 1)
        with self.assertRaises(ValueError):
            Options(repetitions=2, quick_explore=False)

    def test_resume_mid_pair_round2_rollback_cancel_and_budget_shortfall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executed = []
            pause_after_first_slot = {"armed": True}
            opt_dir_ref = {"dir": None}

            def runner(out: Path):
                manifest = read_json(out / "manifest.json")
                cfg = manifest["config"]
                executed.append(out.name)
                opt_dir_ref["dir"] = root / ".optimizations" / manifest["optimization_id"]
                manifest.update(
                    status="completed", git_worktree_dirty=False,
                    measurement_started_at_utc=stamp(1000), measurement_finished_at_utc=stamp(1010),
                )
                for key in ("git_commit", "workload_sha256", "model_weights_digest",
                            "config.json_sha256", "tokenizer_config.json_sha256"):
                    manifest[key] = "fixture"
                write_json(out / "manifest.json", manifest)
                samples = []
                for i in range(11):
                    row = dict(
                        run_id=out.name, timestamp=stamp(1000 + i), sources=dict(kv="vllm", system="proc"),
                        kv=dict(usage_ratio=0.92, counters=dict(
                            prefix_cache_queries_total=i * 200, prefix_cache_hits_total=i * 10)),
                        system=dict(mem_available_mb=7000),
                    )
                    samples.append(row)
                    append_json(out / "snapshots.jsonl", row)
                for i in range(cfg["requests"]):
                    append_json(out / "requests.jsonl", dict(
                        run_id=out.name, request_id=i, case_id="hot" if i % 2 == 0 else f"c-{i}",
                        input_prefix_sha256="hot" if i % 2 == 0 else f"c-{i}",
                        started_at_utc=stamp(1000 + i * 0.5), output_text="ok", finish_reason="stop", success=True,
                    ))
                # Round 1 (concurrency 2->1) wins; Round 2 (cache policy change) regresses throughput by -10% -> rollback!
                ttft = 1000.0
                tok_s = 40.0
                if cfg["concurrency"] == 1:
                    ttft = 850.0
                    tok_s = 40.0
                    if cfg["policy"] != "gpu_only" or cfg["gpu_policy"] != "gpu_lru":
                        ttft = 800.0
                        tok_s = 34.0  # -15% throughput -> rollback!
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
                    diagnosis=repeated_waits() if cfg["concurrency"] > 1 else {}, kv_monitoring=evaluate_monitoring(manifest, samples, [], [], []),
                    gpu_cache=dict(gpu_policy=cfg["gpu_policy"], evicted_blocks=8),
                ))
                # Trigger pause right after the first slot of Round 1 (2nd run overall: initial + 1st side)
                if pause_after_first_slot["armed"] and len(executed) == 2:
                    pause_after_first_slot["armed"] = False
                    (opt_dir_ref["dir"] / "pause.flag").touch()

            base = dict(model_path=tmp, requests=10, concurrency=2, gpu_kv_blocks=33, sample_interval_ms=1000)
            ctrl = Controller(root, runner=runner)
            hist_path = ctrl.start(base, Options(
                strategy="adaptive_multi", quick_explore=True, max_rounds=2, window_seconds=8,
                gpu_policies=["gpu_lfu"], policies=["cpu_lru"], budgets=[72],
            ))
            paused_state = read_json(hist_path)
            self.assertEqual(paused_state["status"], "paused")
            self.assertEqual(len(executed), 2)
            # Resume: should run ONLY the missing side of Round 1 (1 run) + Round 2 (2 runs) = 5 total!
            ctrl2 = Controller(root, runner=runner)
            ctrl2.resume(paused_state["optimization_id"])
            done_state = read_json(hist_path)
            self.assertEqual(done_state["status"], "completed")
            self.assertEqual(len(executed), 5)
            # Round 2 rolled back, so Round 1 winner (concurrency=1, gpu_only) is retained!
            self.assertEqual(done_state["rounds"][0]["outcome"], "provisional_accept")
            self.assertEqual(done_state["rounds"][1]["outcome"], "rollback")
            self.assertEqual(done_state["exploration_config"]["concurrency"], 1)
            self.assertEqual(done_state["exploration_config"]["policy"], "gpu_only")
            self.assertEqual(done_state["best_config"]["concurrency"], 2)

            # Budget shortfall: max_runs=2 (only enough for initial + 1, not a full pair) must NOT run half a pair!
            shortfall_runs = []
            def simple_runner(out: Path):
                shortfall_runs.append(out.name)
                runner(out)
            hist2 = Controller(root, runner=simple_runner).start(base, Options(
                strategy="adaptive_multi", quick_explore=True, max_rounds=2, max_runs=2, window_seconds=8,
                gpu_policies=["gpu_lfu"], policies=["cpu_lru"], budgets=[72],
            ))
            sf_state = read_json(hist2)
            self.assertEqual(len(shortfall_runs), 1)
            self.assertEqual(sf_state["rounds"], [])
            self.assertEqual(sf_state["stop_reason"], "experiment_budget_reached")
            self.assertTrue(any(u.get("kind") == "round_budget_shortfall" for u in sf_state["unexecuted_actions"]))

    def test_qwen3_truncation_rebuild_then_cpu_contention_then_cache_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "Qwen3-8B-AWQ"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(json.dumps({
                "model_type": "qwen3", "num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128,
            }), encoding="utf-8")
            (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

            def runner(out: Path):
                manifest = read_json(out / "manifest.json")
                cfg = manifest["config"]
                manifest.update(
                    status="completed",
                    git_worktree_dirty=False,
                    measurement_started_at_utc=stamp(1000),
                    measurement_finished_at_utc=stamp(1010),
                )
                for key in ("git_commit", "workload_sha256", "model_weights_digest",
                            "config.json_sha256", "tokenizer_config.json_sha256"):
                    manifest[key] = "fixture"
                write_json(out / "manifest.json", manifest)
                samples = []
                for i in range(11):
                    row = dict(
                        run_id=out.name,
                        timestamp=stamp(1000 + i),
                        sources=dict(kv="vllm", system="proc"),
                        kv=dict(usage_ratio=0.92, counters=dict(
                            prefix_cache_queries_total=i * 200,
                            prefix_cache_hits_total=i * 10,
                        )),
                        system=dict(mem_available_mb=7000),
                    )
                    samples.append(row)
                    append_json(out / "snapshots.jsonl", row)
                truncated = not cfg.get("disable_thinking", False)
                for i in range(cfg["requests"]):
                    case = "hot" if i % 2 == 0 else f"c-{i}"
                    append_json(out / "requests.jsonl", dict(
                        run_id=out.name,
                        request_id=i,
                        case_id=case,
                        input_prefix_sha256=case,
                        started_at_utc=stamp(1000 + i * 0.5),
                        output_text="<think>unfinished..." if truncated else "1,2,3",
                        finish_reason="length" if truncated else "stop",
                        success=True,
                    ))
                # Lower concurrency improves TTFT P95 by 15% and keeps throughput within -2%.
                # Switching to gpu_lfu at concurrency=1 improves TTFT P95 another 10%.
                ttft = 1000.0
                tok_s = 40.0
                if cfg["concurrency"] == 1:
                    ttft = 850.0
                    tok_s = 39.2
                    if cfg.get("gpu_policy") == "gpu_lfu" or cfg.get("policy") == "cpu_lru":
                        ttft = 760.0
                        tok_s = 41.0
                write_json(out / "request_summary.json", dict(
                    successful_requests=cfg["requests"],
                    failed_requests=0,
                    client_ttft_ms_p95=ttft,
                    client_e2e_ms_p95=ttft * 2,
                    successful_output_tokens_per_second=tok_s,
                    successful_requests_per_second=2.0,
                    slo={"configured": False},
                ))
                dec_rec = {
                    "final_decision": {
                        "decision": "defer_for_cpu_contention" if cfg["concurrency"] > 1 else "keep_baseline",
                        "recommended_next_action": "compare_cpu_contention" if cfg["concurrency"] > 1 else "none",
                    }
                }
                write_json(out / "analysis.json", dict(
                    diagnosis=repeated_waits() if cfg["concurrency"] > 1 else {},
                    decision_record=dec_rec,
                    kv_monitoring=evaluate_monitoring(manifest, samples, [], [], []),
                    gpu_cache=dict(gpu_policy=cfg["gpu_policy"], evicted_blocks=8),
                ))

            base = dict(
                model_path=str(model_dir),
                requests=10,
                concurrency=2,
                max_tokens=64,
                max_model_len=512,
                gpu_kv_blocks=33,
                sample_interval_ms=1000,
                policy="gpu_only",
                gpu_policy="gpu_lru",
            )
            with patch("tools.kv_capacity._longest", return_value=((64, "c0"), [])):
                # 1) Truncated baseline with disable_thinking=False is blocked by model output protection (no auto mutation).
                blocked_path = optimize(
                    base, root, runner=runner,
                    strategy="adaptive_multi",
                    exploration=True,
                    max_rounds=2,
                    window_seconds=8,
                    gpu_policies=["gpu_lfu", "gpu_clock"],
                    policies=["cpu_lru"],
                    budgets=[72],
                )
                blocked_state = read_json(blocked_path)
                self.assertEqual(blocked_state["stop_reason"], "output_incomplete_or_truncated")
                self.assertFalse(blocked_state["initial"]["config"].get("disable_thinking"))
                self.assertEqual(blocked_state["initial"]["config"]["max_tokens"], 64)
                self.assertNotIn("discarded_initial", blocked_state)
                self.assertEqual(blocked_state["rounds"], [])
                self.assertTrue(any(
                    d["kind"] == "output_protection_blocked" and d["mutated"] is False
                    for d in blocked_state["diagnostics"]
                ))

                # 2) Once user explicitly sets disable_thinking=True, diagnostic contention + cache trial run cleanly.
                hist_path = optimize(
                    dict(base, disable_thinking=True), root, runner=runner,
                    strategy="adaptive_multi",
                    exploration=True,
                    max_rounds=2,
                    window_seconds=8,
                    gpu_policies=["gpu_lfu", "gpu_clock"],
                    policies=["cpu_lru"],
                    budgets=[72],
                )
            state = read_json(hist_path)
            self.assertTrue(state["initial"]["config"].get("disable_thinking"))
            self.assertNotIn("discarded_initial", state)
            # Round 1 was concurrency 2 -> 1 (single variable, fixed GPU blocks) and passed exploration
            r1, r2 = state["rounds"]
            self.assertEqual(r1["action_kind"], "concurrency")
            self.assertEqual(r1["config_diff"], {"concurrency": {"baseline": 2, "candidate": 1}})
            self.assertEqual(r1["outcome"], "provisional_accept")
            self.assertEqual(r1["candidate_config"]["gpu_kv_blocks"], 33)
            # Round 2 ran at concurrency=1 and tested a cache strategy candidate
            self.assertEqual(r2["action_kind"], "cache")
            self.assertEqual(r2["baseline_config"]["concurrency"], 1)
            self.assertIn(r2["candidate_config"]["policy"], ("cpu_lru", "gpu_only"))
            self.assertNotEqual(
                (r2["candidate_config"]["policy"], r2["candidate_config"]["gpu_policy"]),
                (r2["baseline_config"]["policy"], r2["baseline_config"]["gpu_policy"]),
            )
            self.assertEqual(r2["outcome"], "provisional_accept")
            self.assertIsNotNone(r2["vs_baseline"])
            self.assertIsNotNone(r2["vs_initial"])
            # Formal best_config was NOT mutated by short exploration; provisional_config holds winning exploration
            self.assertEqual(state["best_config"]["concurrency"], 2)
            self.assertEqual(state["best_config"]["gpu_policy"], "gpu_lru")
            self.assertEqual(state["best_config"]["policy"], "gpu_only")
            self.assertEqual(state["provisional_config"]["concurrency"], 1)
            self.assertEqual(state["provisional_config"], r2["candidate_config"])
            # Report view & markdown reflect exploration provisional state cleanly
            view = build_optimization_report_view(root, state["optimization_id"])
            self.assertTrue(view["exploration"])
            self.assertEqual(view["basic"]["final_decision"]["decision"], "provisional_adopt")
            self.assertEqual(view["provisional_config"], r2["candidate_config"])
            report_text = (hist_path.parent / "report.md").read_text(encoding="utf-8")
            self.assertIn("快速探索暂优配置", report_text)
            self.assertIn("相对本轮基线", report_text)
            self.assertIn("相对初始配置", report_text)
            self.assertIn("请求吞吐 req/s", report_text)

    def test_p0_path_confinement_before_file_read_on_launch_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("app.main.jobs", Jobs(root)):
                client = TestClient(app_main.app)
                for url in ("/api/v1/runs", "/api/v1/optimizations"):
                    res = client.post(url, json={"model_path": "/etc/passwd", "workload_path": "/etc/passwd"})
                    self.assertEqual(res.status_code, 422, res.text)
                    self.assertNotIn("Expecting value", res.text)

    def test_p0_reanalyze_omits_empty_json_body_in_frontend(self):
        js = Path("app/static/app.js").read_text(encoding="utf-8")
        self.assertNotIn('/analyze`, { method: "POST", body: "{}" }', js)
        self.assertIn('/analyze`, { method: "POST" }', js)

    def test_p0_serve_platform_sets_graceful_shutdown_timeout(self):
        from tools import serve_platform
        with patch.object(serve_platform.platform, "system", return_value="Linux"), \
             patch.object(serve_platform.uvicorn, "run") as run_mock:
            serve_platform.serve(port=8019)
            _, kwargs = run_mock.call_args
            self.assertEqual(kwargs.get("timeout_graceful_shutdown"), 3)

    def test_contract_snapshot_matches_live_interfaces(self):
        static = json.loads(Path("contracts/platform-interface-v1.json").read_text(encoding="utf-8"))
        self.assertEqual(static, integrations.contracts())


if __name__ == "__main__":
    unittest.main()
